"""
Stage 2 - load the CSVs into SQLite, index them, run the analyst queries.

SQLite rather than pandas because an investigator's working language is SQL, and
because these files should port to a bank's warehouse with little change.
"""
from pathlib import Path
import math
import sqlite3
import time

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA, SQL, OUT = ROOT / "data", ROOT / "sql", ROOT / "outputs"

# Indexed for the two access paths the queries use: "this customer in time
# order" for window functions, and joins or group-bys on payee, device, session.
INDEXES = [
    "CREATE UNIQUE INDEX ix_cust ON customers(customer_id)",
    "CREATE UNIQUE INDEX ix_dev ON devices(device_id)",
    "CREATE UNIQUE INDEX ix_sess ON sessions(session_id)",
    "CREATE INDEX ix_sess_cust ON sessions(customer_id, session_start, session_id)",
    "CREATE INDEX ix_sess_dev ON sessions(device_id, customer_id)",
    "CREATE UNIQUE INDEX ix_tx ON transactions(transaction_id)",
    "CREATE INDEX ix_tx_cust ON transactions(customer_id, transaction_time, transaction_id)",
    "CREATE INDEX ix_tx_ben ON transactions(beneficiary_id, customer_id)",
    "CREATE INDEX ix_tx_sess ON transactions(session_id)",
]


def ensure_math(con):
    """SQLite's trig functions are a compile-time option that some Python builds
    leave out. The geo-velocity query needs them, so fill in only what is missing."""
    for name, n, fn in [("sin", 1, math.sin), ("cos", 1, math.cos), ("asin", 1, math.asin),
                        ("sqrt", 1, math.sqrt), ("radians", 1, math.radians),
                        ("power", 2, math.pow)]:
        try:
            con.execute(f"SELECT {name}({','.join(['0.5'] * n)})")
        except sqlite3.OperationalError:
            con.create_function(name, n, fn, deterministic=True)


def main():
    OUT.mkdir(exist_ok=True)
    db = DATA / "warehouse.db"
    db.unlink(missing_ok=True)
    con = sqlite3.connect(db)
    ensure_math(con)
    for table in ["customers", "devices", "sessions", "transactions"]:
        df = pd.read_csv(DATA / f"{table}.csv")
        df.to_sql(table, con, index=False, chunksize=20_000)
        print(f"loaded {table:<13}{len(df):>8,} rows")
    for stmt in INDEXES:
        con.execute(stmt)
    con.execute("ANALYZE")
    con.commit()

    for path in sorted(SQL.glob("*.sql")):
        t0 = time.time()
        df = pd.read_sql_query(path.read_text(encoding="utf-8"), con)
        df.to_csv(OUT / f"sql_{path.stem}.csv", index=False)
        print(f"\n=== {path.name}: {len(df):,} rows in {time.time() - t0:.2f}s")
        print(df.head(8).to_string(index=False))
        if "typology" in df:
            # Hit rate per query: does this pattern find fraud, or only oddity?
            print(f"    rows containing fraud: {(df['typology'] != 'none').mean():.0%}"
                  f"  {df.loc[df['typology'] != 'none', 'typology'].value_counts().to_dict()}")
        elif "is_fraud" in df:
            print(f"    rows that are fraud: {df['is_fraud'].mean():.0%}"
                  f"  {df.loc[df['is_fraud'] == 1, 'fraud_type'].value_counts().to_dict()}")
    con.close()


if __name__ == "__main__":
    main()
