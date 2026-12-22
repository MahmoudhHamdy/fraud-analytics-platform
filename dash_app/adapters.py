"""
One schema, five datasets. Every adapter returns

    transaction_id, event_time, entity_id, counterparty_id, amount, category, is_fraud

plus feature columns, sorted by time. df.attrs carries:
    label, currency   for display
    features          the ONLY columns the model may use (an explicit allow-list,
                      so a label or an identifier cannot slip in by default)
    has_entity        False when the source has no account id to group by
    notes             caveats the app shows on screen
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
EXTERNAL = DATA / "external"
SCHEMA = ["transaction_id", "event_time", "entity_id", "counterparty_id", "amount",
          "category", "is_fraud"]
# Kaggle files can hold millions of rows. Rows are sampled uniformly, never by
# class, so the fraud rate and therefore precision stay honest.
MAX_ROWS = 400_000


class DatasetMissing(FileNotFoundError):
    """The message is written for the user and shown without a stack trace."""


def _need(folder, filename, command):
    path = folder / filename
    if not path.exists():
        raise DatasetMissing(
            f"\nMissing file: {filename}\nExpected at:  {path}\n\nDownload it with:\n  {command}\n")
    return path


def _kaggle(slug, folder, competition=False):
    if competition:
        return (f'kaggle competitions download -c {slug} -p "{folder}"\n'
                f'  then unzip {slug}.zip in that folder '
                f"(accept the competition rules on kaggle.com first)")
    return f'kaggle datasets download -d {slug} -p "{folder}" --unzip'


def _sample(df, notes):
    if len(df) > MAX_ROWS:
        notes.append(f"Uniform random sample of {MAX_ROWS:,} of {len(df):,} rows; fraud rate preserved.")
        df = df.sample(MAX_ROWS, random_state=42)
    return df


def _finish(df, features, label, currency, has_entity=True, notes=()):
    extra = [c for c in dict.fromkeys(features) if c not in SCHEMA]
    keep = SCHEMA + extra + (["fraud_type"] if "fraud_type" in df else [])
    df = df[keep].sort_values(["event_time", "transaction_id"], kind="stable").reset_index(drop=True)
    for c in ("transaction_id", "entity_id", "counterparty_id", "category"):
        df[c] = df[c].astype(str)
    df["is_fraud"] = df["is_fraud"].astype(int)
    df.attrs.update(label=label, currency=currency, features=list(dict.fromkeys(features)),
                    has_entity=has_entity, notes=list(notes))
    return df


def _prior_distinct(df, group, member):
    """Distinct members seen in the group before this row; df must be time-sorted."""
    first = (~df.duplicated([group, member])).astype(int)
    return first.groupby(df[group]).cumsum() - first


def load_synthetic(base=None):
    path = Path(base or DATA) / "features.csv"
    if not path.exists():
        raise DatasetMissing(
            f"\nMissing file: features.csv\nExpected at:  {path}\n\nGenerate it (no download needed) with:\n"
            "  python src/01_generate_data.py\n  python src/03_features.py\n")
    df = pd.read_csv(path, parse_dates=["transaction_time"])
    meta = ["transaction_id", "transaction_time", "customer_id", "beneficiary_id", "device_id",
            "transaction_type", "segment", "is_fraud", "fraud_type"]
    # Exactly the stage 3 features, so this app and stage 5 report the same numbers.
    features = [c for c in df.columns if c not in meta]
    df = df.rename(columns={"transaction_time": "event_time", "customer_id": "entity_id",
                            "beneficiary_id": "counterparty_id", "transaction_type": "category"})
    return _finish(df, features, "Synthetic digital bank", "£",
                   notes=["Synthetic data: absolute metrics are optimistic by construction."])


def load_paysim(base=None):
    folder = Path(base or EXTERNAL / "paysim")
    name = "PS_20174392719_1491204439457_log.csv"
    notes = ["PaySim is itself a simulation. The balance checks use after-payment balances, which a "
             "live system would not have at decision time, so expect flattering scores."]
    df = _sample(pd.read_csv(_need(folder, name, _kaggle("ealaxi/paysim1", folder))), notes)
    # step is an hour counter with no calendar date; the start date is arbitrary.
    df["event_time"] = pd.Timestamp("2025-01-01") + pd.to_timedelta(df["step"], unit="h")
    df["transaction_id"] = "P" + df.index.astype(str)
    # A takeover moves everything there is: amount equals the opening balance.
    df["empties_account"] = ((df["oldbalanceOrg"] > 0)
                             & (df["amount"] >= .99 * df["oldbalanceOrg"])).astype(int)
    df["amount_to_balance"] = (df["amount"] / (df["oldbalanceOrg"] + 1)).clip(upper=100)
    # Do the books reconcile? Gaps mean the ledger did not move as the payment says.
    df["orig_balance_gap"] = (df["oldbalanceOrg"] - df["amount"] - df["newbalanceOrig"]).round(2)
    df["dest_balance_gap"] = (df["oldbalanceDest"] + df["amount"] - df["newbalanceDest"]).round(2)
    df["orig_reconciles"] = (df["orig_balance_gap"].abs() < .01).astype(int)
    df["dest_reconciles"] = (df["dest_balance_gap"].abs() < .01).astype(int)
    df["dest_is_merchant"] = df["nameDest"].str.startswith("M").astype(int)
    df["hour"] = df["step"] % 24
    df = df.rename(columns={"nameOrig": "entity_id", "nameDest": "counterparty_id",
                            "type": "category", "isFraud": "is_fraud"})
    # isFlaggedFraud is left out: it is another system's verdict, not a signal.
    return _finish(df, ["amount", "category", "oldbalanceOrg", "oldbalanceDest", "empties_account",
                        "amount_to_balance", "orig_balance_gap", "dest_balance_gap", "orig_reconciles",
                        "dest_reconciles", "dest_is_merchant", "hour"], "PaySim mobile money", "", notes=notes)


def load_ieee(base=None):
    folder = Path(base or EXTERNAL / "ieee")
    cmd = _kaggle("ieee-fraud-detection", folder, competition=True)
    path = _need(folder, "train_transaction.csv", cmd)
    ident = _need(folder, "train_identity.csv", cmd)
    notes = ["The source publishes no account id; accounts are approximated by card number plus address."]
    cards, counts = [f"card{i}" for i in range(1, 7)], [f"C{i}" for i in range(1, 15)]
    deltas = ["D1", "D2", "D3", "D4", "D10", "D15"]
    # The 339 anonymous V columns are skipped: they triple memory use and an
    # analyst cannot explain any of them to a customer.
    cols = (["TransactionID", "isFraud", "TransactionDT", "TransactionAmt", "ProductCD", "addr1",
             "addr2", "dist1", "P_emaildomain", "R_emaildomain"] + cards + counts + deltas)
    df = _sample(pd.read_csv(path, usecols=cols), notes)
    df = df.merge(pd.read_csv(ident, usecols=["TransactionID", "DeviceType", "DeviceInfo"]),
                  on="TransactionID", how="left")
    df["event_time"] = pd.Timestamp("2017-12-01") + pd.to_timedelta(df["TransactionDT"], unit="s")
    df = df.sort_values(["event_time", "TransactionID"]).reset_index(drop=True)
    df["entity_id"] = df["card1"].astype(str) + "-" + df["addr1"].fillna(0).astype(int).astype(str)
    df["counterparty_id"] = df["R_emaildomain"].fillna("not given")
    df["email_mismatch"] = (df["P_emaildomain"].notna() & df["R_emaildomain"].notna()
                            & (df["P_emaildomain"] != df["R_emaildomain"])).astype(int)
    df["has_identity"] = df["DeviceType"].notna().astype(int)
    g = df.groupby("entity_id")["TransactionAmt"]
    df["prior_txns"] = g.cumcount()
    prior_mean = (g.cumsum() - df["TransactionAmt"]) / df["prior_txns"].replace(0, np.nan)
    df["amt_to_prior_mean"] = df["TransactionAmt"] / prior_mean
    df["hour"] = df["event_time"].dt.hour
    df = df.rename(columns={"TransactionID": "transaction_id", "TransactionAmt": "amount",
                            "ProductCD": "category", "isFraud": "is_fraud"})
    return _finish(df, ["amount", "category", "addr1", "addr2", "dist1", "P_emaildomain",
                        "R_emaildomain", "DeviceType", "email_mismatch", "has_identity", "prior_txns",
                        "amt_to_prior_mean", "hour"] + cards + counts + deltas,
                   "IEEE-CIS card payments", "$", notes=notes)


def load_ecommerce(base=None):
    folder = Path(base or EXTERNAL / "ecommerce")
    path = _need(folder, "Fraud_Data.csv", _kaggle("vbinh002/fraud-ecommerce", folder))
    notes = ["One purchase per user, so there is no account history to compare against."]
    df = _sample(pd.read_csv(path, parse_dates=["signup_time", "purchase_time"]), notes)
    df = df.sort_values(["purchase_time", "user_id"]).reset_index(drop=True)
    # Scripted accounts buy within a second of signing up; people browse first.
    df["secs_signup_to_purchase"] = (df["purchase_time"] - df["signup_time"]).dt.total_seconds()
    df["device_prior_accounts"] = _prior_distinct(df, "device_id", "user_id")
    df["ip_prior_accounts"] = _prior_distinct(df, "ip_address", "user_id")
    df["hour"], df["signup_hour"] = df["purchase_time"].dt.hour, df["signup_time"].dt.hour
    df["transaction_id"] = "E" + df["user_id"].astype(str)
    df = df.rename(columns={"purchase_time": "event_time", "user_id": "entity_id",
                            "device_id": "counterparty_id", "purchase_value": "amount",
                            "source": "category", "class": "is_fraud"})
    return _finish(df, ["amount", "category", "browser", "sex", "age", "secs_signup_to_purchase",
                        "device_prior_accounts", "ip_prior_accounts", "hour", "signup_hour"],
                   "E-commerce first purchases", "$", notes=notes)


def load_creditcard(base=None):
    folder = Path(base or EXTERNAL / "creditcard")
    path = _need(folder, "creditcard.csv", _kaggle("mlg-ulb/creditcardfraud", folder))
    notes = ["Features V1-V28 are anonymised components, so alerts here cannot be explained in "
             "plain English. The source has no card or merchant id."]
    df = _sample(pd.read_csv(path), notes)
    df["event_time"] = pd.Timestamp("2013-09-01") + pd.to_timedelta(df["Time"], unit="s")
    df["transaction_id"] = "K" + df.index.astype(str)
    df["entity_id"] = df["counterparty_id"] = "not provided"
    df["category"] = "card_payment"
    df["hour"] = df["event_time"].dt.hour
    df = df.rename(columns={"Amount": "amount", "Class": "is_fraud"})
    return _finish(df, ["amount", "hour"] + [f"V{i}" for i in range(1, 29)],
                   "European credit cards 2013", "€", has_entity=False, notes=notes)


ADAPTERS = {"synthetic": load_synthetic, "paysim": load_paysim, "ieee": load_ieee,
            "ecommerce": load_ecommerce, "creditcard": load_creditcard}


def load(name, base=None):
    if name not in ADAPTERS:
        raise ValueError(f"unknown dataset '{name}'; choose from {', '.join(ADAPTERS)}")
    return ADAPTERS[name](base)
