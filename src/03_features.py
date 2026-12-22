"""
Stage 3 - one row per transaction, using only what was known at that moment.

POINT-IN-TIME CORRECTNESS. Every history feature is an expanding window shifted
by one row, so no transaction contributes to its own baseline. Computing
"customer average amount" over the whole file lets a fraudulent payment inflate
its own reference point, and lets next month's payments describe today's. The
model then looks excellent in testing and fails in production, where the future
is not available.

verify_point_in_time() proves this instead of asserting it: features are rebuilt
from a file cut off mid-timeline and must match the full build exactly.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
HOME = "GB"
EPOCH = pd.Timestamp("2025-01-01")
META = ["transaction_id", "transaction_time", "customer_id", "beneficiary_id", "device_id",
        "transaction_type", "segment", "is_fraud", "fraud_type"]


def load():
    c = pd.read_csv(DATA / "customers.csv")
    s = pd.read_csv(DATA / "sessions.csv", parse_dates=["session_start"])
    t = pd.read_csv(DATA / "transactions.csv", parse_dates=["transaction_time"])
    return c, s, t


def seconds(ts):
    return (ts - EPOCH).dt.total_seconds().to_numpy()


def trailing(group, t, values, window_s):
    """Count and sum of a group's EARLIER rows within window_s seconds.

    Rows must be sorted by (group, t). Adding a large per-group offset makes one
    global searchsorted equivalent to a per-group one, which avoids a slow loop."""
    span = t.max() + window_s + 1
    key = group * (span + window_s) + t
    start = np.searchsorted(key, key - window_s, side="left")
    cum = np.concatenate([[0.0], np.cumsum(values)])
    i = np.arange(len(t))
    return i - start, cum[i] - cum[start]      # row i itself is excluded


def prior_distinct(df, group, member):
    """Distinct `member` values seen in `group` strictly before each row."""
    first = (~df.duplicated([group, member])).astype(int)
    return first.groupby(df[group]).cumsum() - first


def build(c, s, t):
    s = s.sort_values(["session_start", "session_id"], kind="stable")
    s["device_prior_customers"] = prior_distinct(s, "device_id", "customer_id")
    s["device_prior_sessions"] = s.groupby("device_id").cumcount()

    df = (t.merge(s.drop(columns=["customer_id"]), on="session_id", validate="m:1")
           .merge(c, on="customer_id", validate="m:1")
           .sort_values(["transaction_time", "transaction_id"], kind="stable")
           .reset_index(drop=True))
    f = df[META].copy()
    amt = df["amount"]

    # --- payee context: expanding, in time order ---
    g = df.groupby("beneficiary_id")
    f["ben_prior_payments"] = g.cumcount()
    f["ben_prior_senders"] = prior_distinct(df, "beneficiary_id", "customer_id")
    f["ben_prior_value"] = (g["amount"].cumsum() - amt).round(2)
    f["ben_prior_avg_amount"] = f["ben_prior_value"] / f["ben_prior_payments"].replace(0, np.nan)
    f["cust_ben_prior_payments"] = df.groupby(["customer_id", "beneficiary_id"]).cumcount()
    f["is_new_beneficiary"] = df["is_new_beneficiary"]
    f["beneficiary_age_days"] = df["beneficiary_age_days"]

    # --- amount against the customer's own shifted history ---
    f["amount"] = amt
    f["log_amount"] = np.log1p(amt)
    g = df.groupby("customer_id")["amount"]
    n = g.cumcount()
    prev_sum = g.cumsum() - amt
    prev_sq = (amt ** 2).groupby(df["customer_id"]).cumsum() - amt ** 2
    mean = prev_sum / n.replace(0, np.nan)
    var = (prev_sq / n.replace(0, np.nan) - mean ** 2).clip(lower=0)
    # Under three prior payments a deviation is noise; leave it missing and let
    # the model treat "no baseline yet" as its own state.
    std = np.sqrt(var).where(n >= 3)
    f["cust_prior_txns"] = n
    f["cust_prior_mean"] = mean
    f["amt_to_mean"] = amt / mean
    f["amt_to_max"] = amt / g.transform(lambda x: x.cummax().shift(1))
    f["amt_zscore"] = ((amt - mean) / (std + 1)).clip(-10, 100)
    # customers.typical_txn_amount is deliberately unused: it is the parameter
    # the generator drew amounts from, so using it would be reading the answer key.
    f["amt_to_income"] = amt / df["monthly_income"]

    # --- velocity ---
    by = np.lexsort((df["transaction_id"], df["transaction_time"], df["customer_id"]))
    d = df.iloc[by]
    grp = pd.factorize(d["customer_id"], sort=True)[0].astype(float)
    ts, a = seconds(d["transaction_time"]), d["amount"].to_numpy()
    tiny = (a < 25).astype(float)
    cols = {}
    cols["txns_prev_1h"], cols["value_prev_1h"] = trailing(grp, ts, a, 3600)
    cols["txns_prev_24h"], cols["value_prev_24h"] = trailing(grp, ts, a, 86_400)
    cols["small_txns_prev_1h"] = trailing(grp, ts, tiny, 3600)[1]
    gap = np.diff(ts, prepend=np.nan) / 60
    gap[np.diff(grp, prepend=-1) != 0] = np.nan
    cols["mins_since_prev_txn"] = gap
    for k, v in cols.items():
        f[k] = pd.Series(v, index=d.index)

    # --- device ---
    f["device_prior_customers"] = df["device_prior_customers"]
    f["device_prior_sessions"] = df["device_prior_sessions"]
    f["new_device"] = df["new_device"]

    # --- geography and network ---
    f["is_foreign_ip"] = (df["ip_country"] != HOME).astype(int)
    f["is_foreign_beneficiary"] = (df["beneficiary_country"] != HOME).astype(int)
    f["foreign_ip_and_beneficiary"] = f["is_foreign_ip"] * f["is_foreign_beneficiary"]
    f["is_vpn"], f["is_tor"] = df["is_vpn"], df["is_tor"]

    # --- authentication and behaviour ---
    f["failed_login_count_1h"] = df["failed_login_count_1h"]
    f["password_changed"] = df["password_changed"]
    f["is_remote_access_tool"] = df["is_remote_access_tool"]
    f["typing_speed_cps"] = df["typing_speed_cps"]
    f["mouse_entropy"] = df["mouse_entropy"]
    f["accelerometer_variance"] = df["accelerometer_variance"]
    # Time ELAPSED at the payment, not session_duration_s: total duration is only
    # known after logout, so using it would be a subtle look into the future.
    f["session_elapsed_s"] = (df["transaction_time"] - df["session_start"]).dt.total_seconds()
    f["low_mouse_entropy"] = (df["mouse_entropy"] < .30).astype(int)
    f["fast_typing"] = (df["typing_speed_cps"] > 9).astype(int)
    # Continuous, so "slightly mechanical on both axes" can still register.
    f["robotic_score"] = ((1 - df["mouse_entropy"]) * .5
                          + (df["typing_speed_cps"] / 20).clip(0, 1) * .5).round(4)

    # --- structuring and time ---
    f["near_10k_threshold"] = amt.between(8500, 10_000, inclusive="left").astype(int)
    when = df["transaction_time"].dt
    f["hour"], f["day_of_week"] = when.hour, when.day_of_week
    f["is_night"] = (when.hour < 6).astype(int)
    f["is_weekend"] = (when.day_of_week >= 5).astype(int)

    # --- who and how ---
    f["age"] = df["age"]
    f["is_sme"] = (df["segment"] == "sme").astype(int)
    f["is_api"] = (df["channel"] == "api").astype(int)
    f["is_card_payment"] = (df["transaction_type"] == "card_payment").astype(int)
    return f


def feature_columns(f):
    return [x for x in f.columns if x not in META]


def verify_point_in_time(c, s, t, full):
    """Cut history at mid-timeline and rebuild. Any feature that differs was
    reading the future."""
    cut = t["transaction_time"].quantile(.5)
    early = build(c, s[s["session_start"] <= cut], t[t["transaction_time"] <= cut])
    ref = full[full["transaction_time"] <= cut].reset_index(drop=True)
    assert (early["transaction_id"] == ref["transaction_id"]).all()
    leaks = [x for x in feature_columns(full)
             if not np.allclose(early[x].astype(float), ref[x].astype(float),
                                rtol=1e-6, atol=1e-6, equal_nan=True)]
    if leaks:
        sys.exit(f"POINT-IN-TIME FAILED - features that change with future data: {leaks}")
    print(f"point-in-time check: {len(early):,} rows rebuilt without the future, "
          f"all {len(feature_columns(full))} features identical")


def verify_no_shortcuts(f):
    """Stage 1 checks signals one at a time; leaks also hide in combinations. An
    early version of the generator passed that check and still scored PR-AUC 0.98,
    because only fraudsters ever paid a new payee twice. This searches three-step
    rules for one that isolates most of a typology almost perfectly."""
    cols = feature_columns(f)
    X, fraud = f[cols].astype("float32").fillna(-1), f["is_fraud"] == 1
    worst = []
    for typ in sorted(f.loc[fraud, "fraud_type"].unique()):
        keep = ~fraud | (f["fraud_type"] == typ)
        y = (f.loc[keep, "fraud_type"] == typ).astype(int)
        tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=20, random_state=0)
        leaf = tree.fit(X[keep], y).apply(X[keep])
        g = y.groupby(leaf).agg(["sum", "size"])
        pure = g[g["sum"] / g["size"] >= .98]
        worst.append((typ, pure["sum"].sum() / y.sum()))
    print("shortcut check, share of each typology isolated by simple near-perfect rules: "
          + ", ".join(f"{t} {v:.0%}" for t, v in worst))
    bad = [t for t, v in worst if v > .60]
    if bad:
        sys.exit(f"SHORTCUT CHECK FAILED - the generator gives these away: {bad}")


def main():
    c, s, t = load()
    f = build(c, s, t)
    cols = feature_columns(f)
    print(f"{len(f):,} rows, {len(cols)} features")
    verify_point_in_time(c, s, t, f)
    verify_no_shortcuts(f)

    # Best single feature, direction-free. Anything near 1.0 is a leak.
    y = f["is_fraud"].to_numpy()
    pos, neg = y.sum(), (1 - y).sum()
    ranks = f[cols].astype(float).fillna(-1).rank()
    auc = (ranks[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg)
    auc = auc.where(auc >= .5, 1 - auc).sort_values(ascending=False)
    print("\nstrongest single features (ROC-AUC alone)")
    print(auc.head(12).round(3).to_string())
    f.to_csv(DATA / "features.csv", index=False)


if __name__ == "__main__":
    main()
