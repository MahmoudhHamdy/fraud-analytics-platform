"""
Stage 4 - weighted rule engine: 15 rules, each with a plain-English reason.

A single rule rarely decides. Weights are set so that one strong rule, or two
ordinary ones that corroborate each other, reach the challenge band:
    0-39 allow | 40-69 challenge (step-up authentication) | 70+ analyst review

Weights and thresholds are expert judgement, not fitted. That keeps the rules an
independent second opinion on the model, and gives a new bank with no labelled
fraud something to run on day one.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA, OUT = ROOT / "data", ROOT / "outputs"
CHALLENGE, REVIEW = 40, 70

# (id, weight, reason shown to the analyst, condition)
RULES = [
    ("R01_new_payee_large_amount", 25,
     "Large payment (over 5x this customer's average) to a payee they have never paid",
     lambda d: (d.is_new_beneficiary == 1) & (d.amt_to_mean >= 5) & (d.cust_prior_txns >= 3)),
    ("R02_new_device_foreign_ip", 25,
     "First-seen device connecting from outside the home country",
     lambda d: (d.new_device == 1) & (d.is_foreign_ip == 1)),
    # Three or more, not one: people mistype passwords.
    ("R03_credential_stuffing", 30,
     "Three or more failed logins in the hour before this session",
     lambda d: d.failed_login_count_1h >= 3),
    ("R04_password_change_then_pay", 25,
     "Password changed in the session, then money sent to a new or days-old payee",
     lambda d: (d.password_changed == 1) & (d.beneficiary_age_days <= 7)),
    # API sessions are excluded: a treasury batch is meant to look like a machine.
    # The price is blindness to bots on the API channel, which R11 partly covers.
    ("R05_robotic_session", 40,
     "Typing and pointer movement look automated rather than human",
     lambda d: (d.low_mouse_entropy == 1) & (d.fast_typing == 1) & (d.is_api == 0)),
    ("R06_remote_access_tool", 25,
     "Remote-access software active while paying a recently created payee",
     lambda d: (d.is_remote_access_tool == 1) & (d.beneficiary_age_days <= 30)),
    # Three others, not one: couples and families share devices.
    ("R07_shared_device", 25,
     "Device already used by at least three other customers",
     lambda d: d.device_prior_customers >= 3),
    # Fan-in alone is useless: a utility legitimately has thousands of senders.
    # A structural signal needs a tenure or recency qualifier.
    ("R08_collector_beneficiary", 45,
     "Payee under 60 days old already receiving from four or more unrelated customers",
     lambda d: (d.ben_prior_senders >= 4) & (d.beneficiary_age_days <= 60)),
    ("R09_structuring", 20,
     "Amount sits just under the 10,000 reporting threshold",
     lambda d: d.near_10k_threshold == 1),
    # Value floor excludes in-app purchases; R11 handles the tiny ones.
    ("R10_rapid_fire", 15,
     "Fourth or later payment within an hour",
     lambda d: (d.txns_prev_1h >= 3) & (d.amount >= 25)),
    ("R11_card_testing_burst", 40,
     "Run of very small payments to different merchants within the hour",
     # Different merchants is the qualifier: in-app purchases repeat at one shop.
     lambda d: (d.small_txns_prev_1h >= 4) & (d.is_card_payment == 1)
               & (d.cust_ben_prior_payments == 0)),
    ("R12_night_high_value", 15,
     "High-value payment between midnight and 6am",
     lambda d: (d.is_night == 1) & (d.amt_to_mean >= 3)),
    # R13 and R14 restate evidence R02 already holds (foreign connection, new
    # device), so either one plus R02 stops at 39: being on holiday is one fact.
    ("R13_cross_border_pair", 14,
     "Foreign connection paying a foreign payee",
     lambda d: d.foreign_ip_and_beneficiary == 1),
    ("R14_anonymising_network", 14,
     "Connection through Tor, or a VPN on a first-seen device",
     lambda d: (d.is_tor == 1) | ((d.is_vpn == 1) & (d.new_device == 1))),
    # R01 and R15 both measure "this payment is big". At 14 the pair totals 39, so
    # size alone never triggers a challenge: counting one piece of evidence twice
    # would stop every house deposit. The cost is APP recall (57% down to 7%),
    # which the report discusses rather than hides.
    ("R15_value_spike_vs_income", 14,
     "Single payment above 60% of declared monthly income",
     lambda d: (d.amt_to_income >= .6) & (d.is_sme == 0)),
]


def score(f):
    hits = pd.DataFrame({rid: cond(f).fillna(False).astype(bool)
                         for rid, _, _, cond in RULES}, index=f.index)
    raw = hits.to_numpy() @ np.array([r[1] for r in RULES])
    return hits, np.minimum(raw, 100)


def performance(f, hits):
    fraud = f["is_fraud"] == 1
    total_n, total_v = fraud.sum(), f.loc[fraud, "amount"].sum()
    rows = []
    for rid, w, reason, _ in RULES:
        h = hits[rid]
        tp = h & fraud
        others = hits.drop(columns=rid).any(axis=1)
        rows.append({
            "rule": rid, "weight": w, "alerts": int(h.sum()), "frauds_caught": int(tp.sum()),
            "precision": tp.sum() / max(h.sum(), 1), "recall": tp.sum() / total_n,
            "fraud_value_caught": f.loc[tp, "amount"].sum(),
            "pct_fraud_value": f.loc[tp, "amount"].sum() / total_v,
            # Fraud no other rule touches. A rule with none can be retired.
            "unique_frauds": int((tp & ~others).sum()),
            "reason": reason})
    return pd.DataFrame(rows).sort_values("precision", ascending=False)


def main():
    OUT.mkdir(exist_ok=True)
    f = pd.read_csv(DATA / "features.csv", parse_dates=["transaction_time"])
    hits, s = score(f)
    f["rule_score"] = s
    f["decision"] = np.select([s >= REVIEW, s >= CHALLENGE], ["review", "challenge"], "allow")

    perf = performance(f, hits)
    perf.round(4).to_csv(OUT / "rule_performance.csv", index=False)
    print(perf.drop(columns=["reason", "pct_fraud_value"]).round(3).to_string(index=False))

    alert, fraud = f["rule_score"] >= CHALLENGE, f["is_fraud"] == 1
    tp = alert & fraud
    print("\ndecision bands")
    print(f.groupby("decision")["is_fraud"].agg(transactions="size", fraud="sum",
                                                fraud_rate="mean").round(3).to_string())
    print(f"\nOVERALL  alerts {alert.sum():,} | recall {tp.sum() / fraud.sum():.1%} | "
          f"precision {tp.sum() / alert.sum():.1%} | "
          f"value recall {f.loc[tp, 'amount'].sum() / f.loc[fraud, 'amount'].sum():.1%}")
    by = f[fraud].assign(caught=alert[fraud]).groupby("fraud_type").agg(
        frauds=("caught", "size"), caught=("caught", "sum"), recall=("caught", "mean"))
    print("\nrecall by typology\n" + by.round(3).to_string())

    # Joined so an analyst reads sentences, not rule codes.
    reasons = {r[0]: r[2] for r in RULES}
    H, names = hits.to_numpy(), np.array(hits.columns)
    keep = np.flatnonzero(alert)
    q = f.loc[keep, ["transaction_id", "transaction_time", "customer_id", "beneficiary_id",
                     "transaction_type", "amount", "rule_score", "decision"]].copy()
    q["rules_fired"] = ["|".join(names[H[i]]) for i in keep]
    q["reasons"] = ["; ".join(reasons[n] for n in names[H[i]]) for i in keep]
    q["expected_loss"] = (q["rule_score"] / 100 * q["amount"]).round(2)
    q["is_fraud"], q["fraud_type"] = f.loc[keep, "is_fraud"], f.loc[keep, "fraud_type"]
    q.sort_values("expected_loss", ascending=False).to_csv(OUT / "rule_alerts.csv", index=False)
    # Stages 5 and 6 compare the model with the rules on identical rows.
    f[["transaction_id", "rule_score", "decision"]].to_csv(DATA / "rule_scores.csv", index=False)


if __name__ == "__main__":
    main()
