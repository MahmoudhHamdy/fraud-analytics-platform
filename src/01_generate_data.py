"""
Stage 1 - synthetic digital-banking channel: 90 days, 6,000 customers.

The hard part of synthetic fraud data is not producing fraud, it is producing
genuine behaviour that looks like fraud. Three design decisions do that work:

  1. HARD NEGATIVES  - genuine customers whose signals match a typology.
  2. SKILL SPREAD    - each attack is interpolated from clumsy to sophisticated.
  3. MIMIC STRUCTURE - shared devices, busy payees and new payees also occur in
                       everyday banking.

Remove any one of them and a classifier reaches ROC-AUC 1.0, which says
something about the generator and nothing about fraud.

All people, devices, payees and addresses are invented.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

SEED = 42
N_CUSTOMERS = 6_000
N_BASE_SESSIONS = 87_500
DAYS = 90
START = pd.Timestamp("2025-01-01")
HOME = "GB"
FOREIGN = ["FR", "ES", "US", "AE", "NG", "RO", "RU", "IN", "TH", "TR", "BR", "CN"]
# A notional reporting threshold: what matters is that launderers know where it is.
REPORTING_THRESHOLD = 10_000

# Attack volumes (events, not transactions).
N_ATO, N_MULE_ACCOUNTS, N_COLLECTORS = 105, 220, 14
N_CARDTEST, N_APP, N_RAT = 82, 210, 85

# Hard-negative volumes. Deliberately larger than the attack each one mimics:
# at a real bank the innocent lookalikes always outnumber the criminals.
N_TRAVEL, N_ELDERLY, N_PAYROLL = 520, 560, 75
N_LIFE, N_TREASURY, N_MICRO_BURST = 1_900, 45, 170
N_AGENTS = 18

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
rng = np.random.default_rng(SEED)

DAY_S = 86_400
# Quiet overnight but never empty: shift workers and scheduled payments exist.
HOUR_P = np.array([1.2, .7, .5, .4, .5, 1, 2.2, 4, 5.6, 6.4, 6.6, 6.6,
                   7, 6.6, 6, 5.8, 6, 6.6, 7, 6.8, 6, 4.8, 3.4, 2.2])
HOUR_P = HOUR_P / HOUR_P.sum()
MCC = {"grocery": 5411, "dining": 5812, "digital": 5815, "games": 5816,
       "retail": 5999, "travel": 4722, "fuel": 5541}


def lerp(low, high, skill):
    """Interpolate a parameter from the clumsy to the sophisticated attacker."""
    return low + (high - low) * skill


def skill_draw():
    # Beta(2.2, 2.2): most attackers are middling, both tails are populated.
    return rng.beta(2.2, 2.2)


# --------------------------------------------------------------------------
# Customers, payees, devices
# --------------------------------------------------------------------------
def make_customers():
    seg = rng.choice(["retail", "affluent", "sme"], N_CUSTOMERS, p=[.78, .14, .08])
    med = pd.Series(seg).map({"retail": 3_400, "affluent": 11_000, "sme": 45_000}).to_numpy()
    income = med * rng.lognormal(0, .4, N_CUSTOMERS)
    return pd.DataFrame({
        "customer_id": [f"C{i:05d}" for i in range(N_CUSTOMERS)],
        "age": np.clip(rng.normal(45, 16, N_CUSTOMERS), 18, 90).astype(int),
        "segment": seg,
        "monthly_income": income.round(2),
        "typical_txn_amount": (income * rng.lognormal(np.log(.06), .3, N_CUSTOMERS)).round(2),
        "home_country": HOME,
    })


class Payees:
    """Registry holding each payee's creation time, so beneficiary_age_days is
    always derived from one fact and cannot contradict itself between rows."""

    def __init__(self):
        self.created, self.country, self.mcc = [], [], []

    def add(self, created_s, country=HOME, mcc=6012):
        self.created.append(created_s)
        self.country.append(country)
        self.mcc.append(mcc)
        return len(self.created) - 1


payees = Payees()
devices_os = []


def new_device_id(os_name=None):
    devices_os.append(os_name or rng.choice(["Android", "iOS", "Windows", "macOS"],
                                            p=[.42, .36, .16, .06]))
    return len(devices_os) - 1


# --------------------------------------------------------------------------
# Session behaviour for a genuine person
# --------------------------------------------------------------------------
def human_sessions(n, age):
    """Telemetry for n genuine sessions. The tails matter as much as the centre:
    fast typists and trackpad users stop behavioural biometrics being an oracle."""
    channel = rng.choice(["mobile_app", "web", "api"], n, p=[.68, .30, .02])
    typing = np.clip(rng.normal(5.2 - .022 * (age - 45), 1.1, n), .8, None)
    fast = rng.random(n) < .035
    typing = np.where(fast, rng.uniform(8, 13, n), typing)
    entropy = rng.beta(7, 3.6, n)
    trackpad = rng.random(n) < .045
    entropy = np.where(trackpad, rng.uniform(.08, .35, n), entropy)
    dur = np.clip(rng.lognormal(np.log(210), .6, n), 20, 890)
    long_read = rng.random(n) < .08
    dur = np.where(long_read, rng.uniform(900, 3600, n), dur)
    foreign = rng.random(n) < .025
    vpn = rng.random(n) < np.where(foreign, .45, .04)
    return {
        "channel": channel,
        "ip_country": np.where(foreign, rng.choice(FOREIGN, n), HOME),
        "is_vpn": vpn.astype(int),
        "is_tor": (rng.random(n) < .0012).astype(int),
        "login_outcome": np.where(rng.random(n) < .03, "failed", "success"),
        "failed_login_count_1h": np.where(rng.random(n) < .012, rng.integers(3, 14, n),
                                          rng.poisson(.14, n)),
        "password_changed": (rng.random(n) < .02).astype(int),
        "new_device": (rng.random(n) < .08).astype(int),
        "typing_speed_cps": typing,
        "mouse_entropy": entropy,
        "session_duration_s": dur,
        "accelerometer_variance": np.where(channel == "mobile_app",
                                           rng.lognormal(-1.6, .6, n), 0.0),
        "is_remote_access_tool": (rng.random(n) < .005).astype(int),
    }


def random_times(n):
    """Seconds since START, following the daily activity curve."""
    return (rng.integers(0, DAYS, n) * DAY_S + rng.choice(24, n, p=HOUR_P) * 3600
            + rng.integers(0, 3600, n)).astype(float)


# --------------------------------------------------------------------------
# Everyday genuine activity
# --------------------------------------------------------------------------
def base_activity(cust):
    n = N_BASE_SESSIONS
    w = rng.gamma(2.2, 1, N_CUSTOMERS) + .25
    c = rng.choice(N_CUSTOMERS, n, p=w / w.sum())
    s = human_sessions(n, cust["age"].to_numpy()[c])
    s["cust"], s["t"] = c, random_times(n)

    own = np.array([[new_device_id(), new_device_id()] for _ in range(N_CUSTOMERS)])
    dev = own[c, (rng.random(n) < .18).astype(int)]

    # MIMIC STRUCTURE: ~180 legitimately shared devices (family tablets, an
    # accountant running several SME books), 3-8 unrelated customers on each.
    shared_of = np.full(N_CUSTOMERS, -1)
    pool = rng.permutation(N_CUSTOMERS)
    pos = 0
    for _ in range(180):
        k = rng.integers(3, 9)
        shared_of[pool[pos:pos + k]] = new_device_id()
        pos += k
    use_shared = (shared_of[c] >= 0) & (rng.random(n) < .4)
    dev = np.where(use_shared, shared_of[c], dev)
    # A re-install or a cleared cookie yields a new fingerprint for the same person.
    fresh = np.flatnonzero(s["new_device"] == 1)
    dev[fresh] = [new_device_id() for _ in fresh]
    s["dev"] = dev
    sessions = pd.DataFrame(s)

    # --- payees ---
    # MIMIC STRUCTURE: 120 payees with thousands of senders (utilities, telecoms,
    # government). They are long established, which is what separates them from
    # a collector account.
    fan_in = np.array([payees.add(-rng.uniform(700, 4000) * DAY_S,
                                  mcc=int(rng.choice([4900, 4814, 9311])))
                       for _ in range(120)])
    fan_p = rng.pareto(1.3, 120) + .3
    fan_p /= fan_p.sum()
    merchants = np.array([payees.add(-rng.uniform(60, 3000) * DAY_S,
                                     HOME if rng.random() < .93 else rng.choice(FOREIGN),
                                     int(rng.choice(list(MCC.values()))))
                          for _ in range(3000)])
    # Newly popular genuine payees (a charity appeal, a market stall). Without
    # them "young payee + many senders" would be perfectly predictive.
    popular_created = rng.uniform(-30, 70, 45) * DAY_S
    popular = np.array([payees.add(x) for x in popular_created])
    personal = np.array([[payees.add(-rng.uniform(5, 1500) * DAY_S) for _ in range(4)]
                         for _ in range(N_CUSTOMERS)])

    # --- transactions ---
    n_tx = rng.choice(5, n, p=[.34, .39, .17, .07, .03])
    n_tx[s["login_outcome"] == "failed"] = 0
    si = np.repeat(np.arange(n), n_tx)
    m = len(si)
    tc = c[si]
    t = s["t"][si] + rng.uniform(.05, .98, m) * s["session_duration_s"][si]
    kind = rng.choice(["card_payment", "transfer", "bill_payment", "p2p"], m,
                      p=[.46, .22, .18, .14])
    typical = cust["typical_txn_amount"].to_numpy()[tc]
    scale = pd.Series(kind).map({"card_payment": .35, "transfer": 1.25,
                                 "bill_payment": .7, "p2p": .4}).to_numpy()
    amt = typical * scale * rng.lognormal(0, .75, m)
    micro = (kind == "card_payment") & (rng.random(m) < .10)
    amt = np.where(micro, rng.uniform(.5, 12, m), amt)

    ben = personal[tc, rng.integers(0, 4, m)]
    ben = np.where(kind == "card_payment", rng.choice(merchants, m), ben)
    ben = np.where(kind == "bill_payment", rng.choice(fan_in, m, p=fan_p), ben)
    is_new = np.zeros(m, int)

    # MIMIC STRUCTURE: ~12% of genuine payments go to a first-time payee.
    for i in np.flatnonzero(rng.random(m) < .085):
        is_new[i] = 1
        r = rng.random()
        if r < .05:
            live = np.flatnonzero(popular_created < t[i])
            ben[i] = popular[rng.choice(live)]
        elif r < .72 and kind[i] in ("transfer", "p2p"):
            age_d = rng.exponential(.4) if rng.random() < .6 else rng.uniform(0, 60)
            ben[i] = payees.add(t[i] - age_d * DAY_S,
                                HOME if rng.random() < .92 else rng.choice(FOREIGN))
    tx = pd.DataFrame({"sess": si, "cust": tc, "t": t, "type": kind, "amount": amt,
                       "ben": ben, "is_new_beneficiary": is_new,
                       "is_fraud": 0, "fraud_type": "none", "scenario": "everyday"})

    # People pay a new landlord or builder AGAIN. Without this, "second payment to
    # a payee created last week" happens only in fraud and is a perfect giveaway
    # that no single-signal check would reveal.
    first = tx[(tx["is_new_beneficiary"] == 1) & tx["type"].isin(["transfer", "p2p"])]
    later = tx[(tx["is_new_beneficiary"] == 0) & tx["type"].isin(["transfer", "p2p"])]
    slots = {k: g.to_numpy() for k, g in later.sort_values("t").groupby("cust")["t"]}
    slot_ix = {k: g.index.to_numpy() for k, g in later.sort_values("t").groupby("cust")["t"]}
    for row in first[rng.random(len(first)) < .6].itertuples():
        if row.cust in slots:
            i = np.searchsorted(slots[row.cust], row.t, side="right")
            for ix in slot_ix[row.cust][i:i + rng.integers(1, 4)]:
                tx.at[ix, "ben"] = row.ben
    return sessions, tx, own, merchants


# --------------------------------------------------------------------------
# Event builder shared by hard negatives and attacks
# --------------------------------------------------------------------------
class Events:
    def __init__(self, cust, own, offset):
        self.cust, self.own, self.offset = cust, own, offset
        self.age = cust["age"].to_numpy()
        self.typ = cust["typical_txn_amount"].to_numpy()
        self.sess, self.tx = [], []
        self.live, self.timeout = {}, {}

    def session(self, c, t, **over):
        """Start from a genuine session for this customer, then override. Signals
        an attacker does not touch therefore keep their natural noise."""
        s = {k: v[0] for k, v in human_sessions(1, self.age[[c]]).items()}
        s.update(cust=c, t=t, dev=self.own[c, 0], new_device=0, login_outcome="success")
        s.update(over)
        self.sess.append(s)
        i = len(self.sess) - 1
        self.live[i], self.timeout[i] = i, rng.uniform(900, 3400)
        return self.offset + i

    def pay(self, sess, c, t, amount, ben, new, kind="transfer", fraud="none", scenario=""):
        """Banking sessions time out. A patient attacker spreading payments over an
        afternoon must log in again; otherwise "hours since login" would occur only
        in fraud and hand the model a perfect, fake signal."""
        root = sess - self.offset
        cur = self.live[root]
        if t - self.sess[cur]["t"] > self.timeout[root]:
            again = dict(self.sess[cur], t=t - rng.uniform(25, 400), new_device=0,
                         password_changed=0, failed_login_count_1h=int(rng.poisson(.14)))
            self.sess.append(again)
            cur = self.live[root] = len(self.sess) - 1
        s = self.sess[cur]
        s["session_duration_s"] = max(s["session_duration_s"], t - s["t"] + rng.uniform(5, 60))
        self.tx.append((self.offset + cur, c, t, kind, amount, ben, int(new),
                        int(fraud != "none"), fraud, scenario or fraud))


def fresh_payee(t, age_days, country=HOME, mcc=6012):
    return payees.add(t - age_days * DAY_S, country, mcc)


# --------------------------------------------------------------------------
# HARD NEGATIVES - every row here is genuine
# --------------------------------------------------------------------------
def hard_negatives(ev, cust, merchants):
    seg, age = cust["segment"].to_numpy(), cust["age"].to_numpy()
    everyone = np.arange(N_CUSTOMERS)
    persons, smes = np.flatnonzero(seg != "sme"), np.flatnonzero(seg == "sme")

    # Traveller: same signals as an account takeover.
    for c in rng.choice(everyone, N_TRAVEL, replace=False):
        t, ctry = random_times(1)[0], rng.choice(FOREIGN)
        dev = new_device_id() if rng.random() < .7 else ev.own[c, 0]
        s = ev.session(c, t, ip_country=ctry, is_vpn=int(rng.random() < .55), dev=dev,
                       new_device=int(dev != ev.own[c, 0]),
                       failed_login_count_1h=int(rng.poisson(1.1)),
                       password_changed=int(rng.random() < .22))
        t += rng.uniform(40, 300)
        ben = None
        for _ in range(rng.integers(1, 5)):
            # Deposit then balance to one hotel, or several different payees.
            new = ben is None or rng.random() < .3
            if new:
                ben = fresh_payee(t, rng.exponential(3), ctry if rng.random() < .6 else HOME)
            ev.pay(s, c, t, ev.typ[c] * rng.uniform(1.8, 9), ben, new, scenario="hn_traveller")
            t += rng.uniform(40, 2500)

    # Older customer helped by a relative over remote desktop: same as a RAT.
    # IT support for people of any age makes up the rest.
    helped = np.concatenate([rng.choice(np.flatnonzero(age >= 58), int(N_ELDERLY * .6)),
                             rng.choice(everyone, N_ELDERLY - int(N_ELDERLY * .6))])
    for c in helped:
        t = random_times(1)[0]
        s = ev.session(c, t, is_remote_access_tool=1, channel="web",
                       mouse_entropy=rng.uniform(.05, .45), accelerometer_variance=0.0,
                       typing_speed_cps=rng.uniform(2.5, 14),
                       session_duration_s=rng.uniform(300, 2600))
        t += rng.uniform(30, 280)
        ben = fresh_payee(t, rng.exponential(3))
        for j in range(rng.choice([1, 2, 3], p=[.5, .3, .2])):
            ev.pay(s, c, t, ev.typ[c] * rng.uniform(2, 11), ben, j == 0,
                   scenario="hn_remote_help")
            t += rng.uniform(30, 900)

    # SME payroll: same as mule structuring.
    for c in rng.choice(smes, N_PAYROLL, replace=False):
        t = random_times(1)[0]
        s = ev.session(c, t, channel="web", accelerometer_variance=0.0,
                       session_duration_s=rng.uniform(600, 2400))
        for _ in range(rng.integers(6, 19)):
            t += rng.uniform(15, 150)
            ev.pay(s, c, t, rng.uniform(6500, 9900), fresh_payee(t, rng.uniform(0, 40)), 1,
                   scenario="hn_payroll")

    # One-off life purchase: same as an APP scam. One payment, 8-28x normal, to
    # a payee set up that morning.
    for c in rng.choice(N_CUSTOMERS, N_LIFE, replace=False):
        t = random_times(1)[0]
        long = rng.random() < .5
        dur = rng.uniform(900, 3600) if long else rng.uniform(150, 900)
        s = ev.session(c, t, session_duration_s=dur)
        t += dur * rng.uniform(.4, .95)
        ev.pay(s, c, t, ev.typ[c] * rng.uniform(8, 28),
               fresh_payee(t, rng.uniform(0, .5) if rng.random() < .65 else rng.uniform(0, 3)), 1,
               scenario="hn_life_purchase")

    # Corporate treasury batch over API: same as a bot.
    for c in rng.choice(smes, N_TREASURY, replace=False):
        t = random_times(1)[0]
        s = ev.session(c, t, channel="api", mouse_entropy=0.0, accelerometer_variance=0.0,
                       typing_speed_cps=rng.uniform(14, 28), session_duration_s=rng.uniform(20, 200))
        for _ in range(rng.integers(8, 26)):
            t += rng.uniform(.5, 8)
            ev.pay(s, c, t, ev.typ[c] * rng.lognormal(.2, .8),
                   fresh_payee(t, rng.uniform(0, 400)), rng.random() < .35,
                   scenario="hn_treasury")

    # Runs of tiny payments - in-app purchases at one shop, or a day of transit
    # taps and vending machines across many: same as card testing.
    for c in rng.choice(everyone, N_MICRO_BURST, replace=False):
        t = random_times(1)[0]
        over = {"session_duration_s": rng.uniform(300, 3400)}
        if rng.random() < .5:
            over.update(channel="web", accelerometer_variance=0.0)
        if rng.random() < .3:                # autofill and macros look scripted
            over.update(typing_speed_cps=rng.uniform(8, 16), mouse_entropy=rng.uniform(.03, .4))
        s = ev.session(c, t, **over)
        shops = rng.choice(merchants, 3 if rng.random() < .4 else 14)
        seen, pace = set(), rng.uniform(15, 500)
        for _ in range(rng.integers(4, 15)):
            t += rng.exponential(pace) + 4
            shop = rng.choice(shops)
            amount = rng.uniform(.6, 22) if rng.random() < .88 else ev.typ[c] * rng.uniform(.5, 5)
            ev.pay(s, c, t, amount, shop, shop not in seen and rng.random() < .8,
                   kind="card_payment", scenario="hn_micro_burst")
            seen.add(shop)

    # A new letting agent, school or solicitor's client account: young payee, many
    # unrelated senders, thousands each. Same as a mule collector, and the reason
    # the collector rule can recommend a review but not a block.
    for _ in range(N_AGENTS):
        opened = rng.uniform(-15, 60)
        ben = payees.add((opened - rng.uniform(0, 40)) * DAY_S)
        centre = rng.uniform(1800, 8200)
        for c in rng.choice(everyone, rng.integers(8, 26), replace=False):
            fee = np.clip(centre * rng.lognormal(0, .3), 600, 12_000)
            n = rng.integers(1, 4)
            days = np.sort(rng.uniform(max(opened, 0), min(max(opened, 0) + 30, DAYS), n))
            for j, d in enumerate(days):
                t = np.floor(d) * DAY_S + rng.choice(24, p=HOUR_P) * 3600 + rng.uniform(0, 3500)
                s = ev.session(c, t)
                ev.pay(s, c, t + rng.uniform(30, 300), fee * rng.uniform(.9, 1.1), ben, j == 0,
                       scenario="hn_new_agent")


# --------------------------------------------------------------------------
# ATTACKS
# --------------------------------------------------------------------------
def attack_time(skill):
    """Clumsy attackers lean towards 3am; careful ones hide in business hours.
    A lean, not a rule: if every clumsy attack came at night, the clock alone
    would find half of all fraud."""
    if rng.random() < skill:
        hour = rng.uniform(9, 18)
    elif rng.random() < .5:
        hour = rng.uniform(0, 5.5)
    else:
        hour = rng.choice(24, p=HOUR_P) + rng.random()
    return rng.integers(2, DAYS) * DAY_S + hour * 3600


def attacks(ev, cust, merchants):
    seg = cust["segment"].to_numpy()
    # Every segment is attacked. Exempting SMEs would let the model learn that
    # being a business is proof of innocence.
    victims = np.arange(N_CUSTOMERS)

    # ATO - stolen credentials, account drained in a few hits.
    for c in rng.choice(victims, N_ATO, replace=False):
        k, t = skill_draw(), 0
        t = attack_time(k)
        abroad = rng.random() > k
        new_dev = rng.random() > k * .75     # skilled attackers replay an aged profile
        for _ in range(int(lerp(3, 0, k))):
            ev.session(c, t - rng.uniform(60, 1500), login_outcome="failed",
                       ip_country=rng.choice(FOREIGN) if abroad else HOME)
        s = ev.session(
            c, t, dev=new_device_id() if new_dev else ev.own[c, 0], new_device=int(new_dev),
            ip_country=rng.choice(FOREIGN) if abroad else HOME,
            is_vpn=int(rng.random() < lerp(.9, .1, k)), is_tor=int(rng.random() < lerp(.25, 0, k)),
            failed_login_count_1h=int(rng.poisson(lerp(9, .1, k))),
            password_changed=int(rng.random() < lerp(.95, .1, k)),
            typing_speed_cps=max(1, rng.normal(lerp(10, 5.2, k), 1.4)),
            mouse_entropy=np.clip(rng.normal(lerp(.25, .64, k), .13), .02, .98))
        ben = fresh_payee(t, rng.uniform(0, lerp(.05, 25, k)),
                          rng.choice(FOREIGN) if rng.random() > k else HOME)
        for j in range(rng.integers(2, 6)):
            t += rng.uniform(40, lerp(200, 5000, k))
            ev.pay(s, c, t, ev.typ[c] * rng.uniform(lerp(5, 1.8, k), lerp(14, 5, k)),
                   ben, j == 0, fraud="ATO")

    # MULE - accounts funnelling to a small set of collectors under the threshold.
    mules = rng.choice(np.flatnonzero(seg != "affluent"), N_MULE_ACCOUNTS, replace=False)
    rings = [{"skill": skill_draw(), "open": rng.uniform(-10, 60)} for _ in range(N_COLLECTORS)]
    for r in rings:
        k = r["skill"]
        r["ben"] = payees.add((r["open"] - rng.uniform(0, lerp(4, 90, k))) * DAY_S)
        r["devs"] = [new_device_id("Android") for _ in range(rng.integers(1, 4))]
    for i, c in enumerate(mules):
        r = rings[i % N_COLLECTORS]
        k = r["skill"]
        n = rng.integers(1, 5)
        # Drawn inside the window rather than clipped to it, so changing the ring
        # dates can never pile payments onto the final day.
        first = max(r["open"], 0)
        day = np.floor(rng.uniform(first, min(first + 30, DAYS), n))
        # Sorted, so "first payment to this payee" really is the earliest one.
        times = np.sort(day * DAY_S + rng.choice(24, n, p=HOUR_P) * 3600 + rng.uniform(0, 3500, n))
        for j, t in enumerate(times):
            on_ring_device = rng.random() < lerp(.9, .15, k)
            s = ev.session(c, t, dev=rng.choice(r["devs"]) if on_ring_device else ev.own[c, 0],
                           new_device=int(on_ring_device and j == 0))
            lo, hi = lerp(8600, 1500, k), lerp(9950, 8800, k)
            ev.pay(s, c, t + rng.uniform(30, 300), rng.uniform(lo, hi), r["ben"], j == 0,
                   fraud="MULE")

    # CARDTEST - a burst of probes to find live cards, then a cash-out.
    for c in rng.choice(victims, N_CARDTEST, replace=False):
        k = skill_draw()
        t = attack_time(k)
        bot = rng.random() > k
        s = ev.session(c, t, channel=rng.choice(["web", "api", "mobile_app"], p=[.55, .15, .3]),
                       accelerometer_variance=0.0 if rng.random() < .7 else rng.lognormal(-1.6, .6),
                       dev=new_device_id() if rng.random() > k * .7 else ev.own[c, 0],
                       ip_country=rng.choice(FOREIGN) if rng.random() > .35 + k * .65 else HOME,
                       typing_speed_cps=rng.uniform(9, 20) if bot else max(1, rng.normal(5.5, 1.3)),
                       mouse_entropy=rng.uniform(0, .25) if bot else rng.beta(7, 3.6))
        ev.sess[-1]["new_device"] = int(ev.sess[-1]["dev"] != ev.own[c, 0])
        n = int(rng.integers(8, 17))
        for j in range(n):
            t += rng.uniform(4, lerp(40, 1500, k))
            if j < n - 2:
                a = rng.uniform(.5, lerp(4, 25, k))
            else:                            # escalation once a card is known to be live
                a = ev.typ[c] * rng.uniform(2, lerp(14, 6, k))
            ev.pay(s, c, t, a, rng.choice(merchants), rng.random() < .8,
                   kind="card_payment", fraud="CARDTEST")

    # APP - the genuine customer on their own device, persuaded by a scammer.
    # Session telemetry is untouched because there is nothing to touch: the only
    # difference from a life purchase is what the customer was told on the phone.
    for c in rng.choice(N_CUSTOMERS, N_APP, replace=False):
        k, t = skill_draw(), random_times(1)[0]
        long = rng.random() < .65
        dur = rng.uniform(900, 3600) if long else rng.uniform(150, 900)
        s = ev.session(c, t, session_duration_s=dur)
        t += dur * rng.uniform(.4, .95)
        ev.pay(s, c, t, ev.typ[c] * rng.uniform(lerp(10, 6, k), lerp(32, 22, k)),
               fresh_payee(t, rng.uniform(0, lerp(.3, 3, k))), 1, fraud="APP")

    # RAT - right device, right location, wrong hands.
    for c in rng.choice(victims, N_RAT, replace=False):
        k = skill_draw()
        t = attack_time(k)
        s = ev.session(c, t, is_remote_access_tool=int(rng.random() < lerp(1, .4, k)),
                       channel="web", accelerometer_variance=0.0,
                       mouse_entropy=np.clip(rng.normal(lerp(.1, .52, k), .11), 0, .98),
                       typing_speed_cps=max(1, rng.normal(lerp(13, 6, k), 1.6)),
                       session_duration_s=rng.uniform(200, 2400))
        ben = fresh_payee(t, rng.uniform(0, lerp(.1, 20, k)))
        for j in range(rng.integers(1, 4)):
            t += rng.uniform(30, lerp(200, 1200, k))
            ev.pay(s, c, t, ev.typ[c] * rng.uniform(lerp(5, 2, k), lerp(13, 6, k)),
                   ben, j == 0, fraud="RAT")


# --------------------------------------------------------------------------
# Assemble and write
# --------------------------------------------------------------------------
def finalise(cust, sessions, tx):
    horizon = DAYS * DAY_S - 1
    # Identifiers are assigned only after sorting on time. Numbering rows in the
    # order they were generated would put all fraud in one id range.
    # Payments running past the last midnight are dropped, not clipped: clipping
    # would pile them onto one identical timestamp.
    tx = tx[(tx["t"] >= 0) & (tx["t"] <= horizon)]
    sessions = sessions[(sessions["t"] >= 0) & (sessions["t"] <= horizon)].sort_values("t")
    sid = pd.Series([f"S{i:06d}" for i in range(len(sessions))], index=sessions.index)
    tx = tx[tx["sess"].isin(sessions.index)].sort_values("t").reset_index(drop=True)

    perm_d = rng.permutation(len(devices_os))
    perm_b = rng.permutation(len(payees.created))
    created = np.array(payees.created)

    # Addresses sit in the private 10.0.0.0/8 range so no real host can ever
    # appear in a fraud list; the second octet encodes the country.
    octet = {c: i + 1 for i, c in enumerate([HOME] + FOREIGN)}
    n = len(sessions)
    ip = [f"10.{octet[c]}.{a}.{b}" for c, a, b in
          zip(sessions["ip_country"], rng.integers(0, 256, n), rng.integers(1, 255, n))]
    cid = cust["customer_id"].to_numpy()

    out_s = pd.DataFrame({
        "session_id": sid.to_numpy(), "customer_id": cid[sessions["cust"]],
        "device_id": [f"D{x:06d}" for x in perm_d[sessions["dev"].astype(int)]],
        "session_start": (START + pd.to_timedelta(sessions["t"].round(), unit="s")).to_numpy(),
        "channel": sessions["channel"].to_numpy(),
        "os": np.array(devices_os)[sessions["dev"].astype(int)],
        "ip_address": ip})
    for col in ["ip_country", "is_vpn", "is_tor", "login_outcome", "failed_login_count_1h",
                "password_changed", "new_device", "typing_speed_cps", "mouse_entropy",
                "session_duration_s", "accelerometer_variance", "is_remote_access_tool"]:
        out_s[col] = sessions[col].to_numpy()
    out_s = out_s.round({"typing_speed_cps": 2, "mouse_entropy": 3,
                         "session_duration_s": 0, "accelerometer_variance": 4})

    b = tx["ben"].astype(int).to_numpy()
    out_t = pd.DataFrame({
        "transaction_id": [f"T{i:06d}" for i in range(len(tx))],
        "session_id": sid.loc[tx["sess"]].to_numpy(), "customer_id": cid[tx["cust"]],
        "transaction_time": START + pd.to_timedelta(tx["t"].round(), unit="s"),
        "transaction_type": tx["type"], "amount": tx["amount"].clip(lower=.5).round(2),
        "beneficiary_id": [f"B{x:06d}" for x in perm_b[b]],
        "beneficiary_country": np.array(payees.country)[b],
        "beneficiary_age_days": np.floor((tx["t"].to_numpy() - created[b]) / DAY_S)
                                  .clip(min=0).astype(int),
        "is_new_beneficiary": tx["is_new_beneficiary"], "mcc": np.array(payees.mcc)[b],
        "is_fraud": tx["is_fraud"], "fraud_type": tx["fraud_type"]})

    used = out_s.groupby("device_id").agg(os=("os", "first"), first_seen=("session_start", "min"))
    # The scenario label (which hard negative a row came from) goes to its own
    # file. It is an answer key for error analysis; keeping it out of the
    # transactions table means no later stage can pick it up as a feature.
    key = pd.DataFrame({"transaction_id": out_t["transaction_id"], "scenario": tx["scenario"]})
    return out_s, out_t, used.reset_index(), key


def acceptance(cust, s, t):
    fr = t[t["is_fraud"] == 1]
    print(f"customers {len(cust):,} | devices {s['device_id'].nunique():,} | "
          f"sessions {len(s):,} | transactions {len(t):,}")
    print(f"fraud rate {t['is_fraud'].mean():.2%} by count, "
          f"{fr['amount'].sum() / t['amount'].sum():.2%} by value")
    print(f"value at risk {fr['amount'].sum():,.0f}\n")
    g = fr.groupby("fraud_type")["amount"].agg(["count", "sum", "median"])
    g["pct_cases"] = 100 * g["count"] / g["count"].sum()
    g["pct_value"] = 100 * g["sum"] / g["sum"].sum()
    print(g.round(1).to_string(), "\n")

    j = t.merge(s.drop(columns="customer_id"), on="session_id")
    sig = pd.DataFrame({
        "is_new_beneficiary": j["is_new_beneficiary"] == 1,
        "new_device": j["new_device"] == 1,
        "is_remote_access_tool": j["is_remote_access_tool"] == 1,
        "near_10k_threshold": j["amount"].between(8500, REPORTING_THRESHOLD, inclusive="left"),
        "is_foreign_ip": j["ip_country"] != HOME,
        "password_changed": j["password_changed"] == 1,
        "is_tor": j["is_tor"] == 1,
        "failed_logins>=3": j["failed_login_count_1h"] >= 3,
        "low_mouse_entropy": j["mouse_entropy"] < .3,
        "fast_typing": j["typing_speed_cps"] > 9,
    })
    rows = [{"signal": c, "n": int(m.sum()), "fraud_rate_when_1": j.loc[m, "is_fraud"].mean(),
             "fraud_rate_when_0": j.loc[~m, "is_fraud"].mean(),
             "share_of_fraud": m[j["is_fraud"] == 1].mean()} for c, m in sig.items()]
    r = pd.DataFrame(rows)
    print("Fraud rate conditional on each signal")
    print(r.round(3).to_string(index=False))
    # 60% is far below "100% predictive" on purpose: a signal that strong would
    # already make the model's job trivial.
    bad = r[r["fraud_rate_when_1"] > .60]
    if len(bad):
        print("\nACCEPTANCE FAILED - over-predictive:", ", ".join(bad["signal"]))
        sys.exit(1)
    print("\nACCEPTANCE PASSED - no single signal is close to decisive")


def main():
    DATA.mkdir(exist_ok=True)
    cust = make_customers()
    sessions, tx, own, merchants = base_activity(cust)
    ev = Events(cust, own, len(sessions))
    hard_negatives(ev, cust, merchants)
    attacks(ev, cust, merchants)
    sessions = pd.concat([sessions, pd.DataFrame(ev.sess)], ignore_index=True)
    tx = pd.concat([tx, pd.DataFrame(ev.tx, columns=tx.columns)], ignore_index=True)
    s, t, d, key = finalise(cust, sessions, tx)
    cust.to_csv(DATA / "customers.csv", index=False)
    d.to_csv(DATA / "devices.csv", index=False)
    s.to_csv(DATA / "sessions.csv", index=False)
    t.to_csv(DATA / "transactions.csv", index=False)
    key.to_csv(DATA / "scenario_key.csv", index=False)
    acceptance(cust, s, t)


if __name__ == "__main__":
    main()
