"""
Adapter tests that need no Kaggle account.

Fixtures copy each real file's column names and dtypes, so a renamed or wrongly
typed column fails here and not in front of a user. They check plumbing only:
the values are random, so no score produced from them means anything.

Run: python dash_app/test_adapters.py
"""
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd

import adapters
import model

N = 3000
rng = np.random.default_rng(0)


def _label(rate=.06):
    return (rng.random(N) < rate).astype(int)


def make_paysim(d):
    old, amt = rng.uniform(0, 1e5, N).round(2), rng.lognormal(9, 1.5, N).round(2)
    od = rng.uniform(0, 1e6, N).round(2)
    pd.DataFrame({
        "step": np.sort(rng.integers(1, 744, N)),
        "type": rng.choice(["PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"], N), "amount": amt,
        "nameOrig": [f"C{x}" for x in rng.integers(1e8, 2e9, N)], "oldbalanceOrg": old,
        "newbalanceOrig": np.clip(old - amt, 0, None).round(2),
        "nameDest": [f"{rng.choice(['C', 'M'])}{x}" for x in rng.integers(1e8, 2e9, N)],
        "oldbalanceDest": od, "newbalanceDest": (od + amt).round(2), "isFraud": _label(),
        "isFlaggedFraud": 0}).to_csv(d / "PS_20174392719_1491204439457_log.csv", index=False)


def make_ieee(d):
    gap = lambda v, p=.3: np.where(rng.random(N) < p, np.nan, v)
    mails = np.array(["gmail.com", "yahoo.com", "anonymous.com", None], dtype=object)
    t = {"TransactionID": np.arange(2987000, 2987000 + N), "isFraud": _label(),
         "TransactionDT": np.sort(rng.integers(86400, 15811131, N)),
         "TransactionAmt": rng.lognormal(4, 1, N).round(3),
         "ProductCD": rng.choice(list("WCRHS"), N), "card1": rng.integers(1000, 18397, N),
         "card2": gap(rng.integers(100, 600, N), .02), "card3": gap(np.full(N, 150.0), .01),
         "card4": rng.choice(["visa", "mastercard", "discover"], N), "card5": gap(rng.integers(100, 238, N), .02),
         "card6": rng.choice(["debit", "credit"], N), "addr1": gap(rng.integers(100, 541, N), .1),
         "addr2": gap(np.full(N, 87.0), .1), "dist1": gap(rng.integers(0, 5000, N), .6),
         "dist2": np.nan, "P_emaildomain": rng.choice(mails, N), "R_emaildomain": rng.choice(mails, N)}
    t.update({f"C{i}": rng.poisson(2, N).astype(float) for i in range(1, 15)})
    t.update({f"D{i}": gap(rng.integers(0, 640, N)) for i in range(1, 16)})
    t.update({f"M{i}": rng.choice(["T", "F"], N) for i in range(1, 10)})
    t.update({f"V{i}": rng.random(N) for i in range(1, 6)})
    pd.DataFrame(t).to_csv(d / "train_transaction.csv", index=False)
    k = N // 4                                # only about a quarter have identity rows
    pd.DataFrame({"TransactionID": rng.choice(t["TransactionID"], k, replace=False),
                  "id_01": rng.normal(-10, 5, k), "DeviceType": rng.choice(["mobile", "desktop"], k),
                  "DeviceInfo": rng.choice(["Windows", "iOS Device"], k)}
                 ).to_csv(d / "train_identity.csv", index=False)


def make_ecommerce(d):
    signup = pd.Timestamp("2015-01-01") + pd.to_timedelta(rng.integers(0, 200 * 86400, N), unit="s")
    buy = signup + pd.to_timedelta(rng.integers(1, 120 * 86400, N), unit="s")
    pd.DataFrame({
        "user_id": rng.permutation(400000)[:N], "signup_time": signup.strftime("%Y-%m-%d %H:%M:%S"),
        "purchase_time": buy.strftime("%Y-%m-%d %H:%M:%S"), "purchase_value": rng.integers(9, 154, N),
        "device_id": rng.choice(["".join(rng.choice(list("ABCDEFGHIJ"), 13)) for _ in range(2500)], N),
        "source": rng.choice(["SEO", "Ads", "Direct"], N), "browser": rng.choice(["Chrome", "Safari", "IE"], N),
        "sex": rng.choice(["M", "F"], N), "age": rng.integers(18, 76, N),
        "ip_address": rng.uniform(5e4, 4.29e9, N), "class": _label(.09)}
    ).to_csv(d / "Fraud_Data.csv", index=False)


def make_creditcard(d):
    c = {"Time": np.sort(rng.integers(0, 172792, N)).astype(float)}
    c.update({f"V{i}": rng.normal(0, 1, N) for i in range(1, 29)})
    pd.DataFrame({**c, "Amount": rng.lognormal(3, 1.4, N).round(2), "Class": _label()}
                 ).to_csv(d / "creditcard.csv", index=False)


FIXTURES = {"paysim": make_paysim, "ieee": make_ieee, "ecommerce": make_ecommerce,
            "creditcard": make_creditcard}


def check_schema(df):
    assert list(df.columns[:7]) == adapters.SCHEMA, "schema columns missing or out of order"
    assert len(df) > 0, "no rows"
    assert df["transaction_id"].is_unique, "duplicate transaction_id"
    assert pd.api.types.is_datetime64_any_dtype(df["event_time"]), "event_time is not a datetime"
    assert df[["event_time", "amount", "entity_id", "category"]].notna().all().all(), "null core value"
    assert set(df["is_fraud"].unique()) == {0, 1}, "label is not binary"
    assert df["event_time"].is_monotonic_increasing, "not sorted by time"
    f = df.attrs["features"]
    assert f and set(f) <= set(df.columns), "feature list does not match columns"
    banned = {"is_fraud", "fraud_type", "transaction_id", "entity_id", "counterparty_id"}
    assert not banned & set(f), "label or identifier offered to the model"
    assert {"label", "currency", "has_entity", "notes"} <= set(df.attrs), "attrs incomplete"


def check_missing(name):
    with tempfile.TemporaryDirectory() as empty:
        try:
            adapters.load(name, empty)
        except adapters.DatasetMissing as e:
            want = "python src/" if name == "synthetic" else "kaggle "
            assert "Missing file:" in str(e) and want in str(e), "unhelpful error message"
        else:
            raise AssertionError("missing file did not raise")


def check_fallback(df):
    """Leave only 3 frauds after the cut: the split must turn random AND say so."""
    few = df.copy()
    late = few.index[(few["is_fraud"] == 1) & (few.index > .5 * len(few))]
    few.loc[late[:-3], "is_fraud"] = 0
    _, kind, _, warning = model.split(few)
    assert kind == "random" and "optimistic" in warning, "silent fallback to a random split"


def main():
    results = []

    def run(name, check, fn):
        try:
            out = fn()
            results.append((name, check, "PASS", ""))
            return out
        except Exception as e:                # report every adapter, not just the first failure
            results.append((name, check, "FAIL", f"{type(e).__name__}: {e}"))

    model_cache = model.CACHE
    with tempfile.TemporaryDirectory() as tmp:
        model.CACHE = Path(tmp) / "cache"     # never mix fixture scores with real ones
        for name in adapters.ADAPTERS:
            run(name, "missing file message", lambda: check_missing(name))
            base = None
            if name in FIXTURES:
                base = Path(tmp) / name
                base.mkdir()
                FIXTURES[name](base)
            elif not (adapters.DATA / "features.csv").exists():
                results.append((name, "load", "SKIP", "run stages 1 and 3 first"))
                continue
            df = run(name, "load", lambda: adapters.load(name, base))
            if df is None:
                continue
            run(name, "schema", lambda: check_schema(df))
            if name in FIXTURES:              # stage 5 already exercises the synthetic model
                def roundtrip():
                    a, info = model.score_dataset(df, name)
                    b, _ = model.score_dataset(df, name)
                    assert info["test_rows"] == len(a) and a["score"].between(0, 1).all()
                    assert np.allclose(a["score"], b["score"]), "cache changed the scores"
                run(name, "score and cache", roundtrip)
            if name == "paysim":
                run(name, "random-split warning", lambda: check_fallback(df))
    model.CACHE = model_cache

    print(f"{'dataset':<12}{'check':<24}{'result':<8}detail")
    print("-" * 60)
    for r in results:
        print(f"{r[0]:<12}{r[1]:<24}{r[2]:<8}{r[3]}")
    failed = sum(r[2] == "FAIL" for r in results)
    print("-" * 60 + f"\n{len(results) - failed} of {len(results)} passed or skipped, {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
