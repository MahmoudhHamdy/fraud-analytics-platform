"""
Dataset-agnostic scoring: any frame from adapters.py in, a scored test period out.

Only the held-out period is returned. Showing scores on training rows would make
every chart in the app look better than the model is.
"""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

# scikit-learn is imported inside the functions that train. With cached scores it
# is never needed, and skipping it halves startup on a small hosted server.

CACHE = Path(__file__).resolve().parents[1] / "data" / "cache"
SEED, TRAIN_SHARE = 42, .70
# Below this many frauds on either side of the cut, recall moves by several
# points per case and a time split measures luck.
MIN_POSITIVES = 25
PARAMS = dict(learning_rate=.06, max_iter=250, max_leaf_nodes=15, min_samples_leaf=40,
              l2_regularization=2.0, early_stopping=False, random_state=SEED)


def _fingerprint(df, name):
    """Cache key covering the data, the feature list and the settings, so that
    regenerated data can never be shown with an old model's scores."""
    h = hashlib.sha256(json.dumps([name, df.attrs["features"], PARAMS, TRAIN_SHARE,
                                   MIN_POSITIVES], sort_keys=True).encode())
    h.update(pd.util.hash_pandas_object(df, index=False).to_numpy().tobytes())
    return h.hexdigest()[:16]


def _save(df, stem):
    try:
        df.to_parquet(stem.with_suffix(".parquet"), index=False)
    except ImportError:                       # no parquet engine installed
        df.to_csv(stem.with_suffix(".csv"), index=False)


def _read(stem):
    pq, csv = stem.with_suffix(".parquet"), stem.with_suffix(".csv")
    if pq.exists():
        try:
            return pd.read_parquet(pq)
        except ImportError:
            pass
    return pd.read_csv(csv) if csv.exists() else None


def split(df):
    """Time split, or a random one with a warning when frauds are too few."""
    t0, t1 = df["event_time"].min(), df["event_time"].max()
    cut = t0 + TRAIN_SHARE * (t1 - t0)
    train = (df["event_time"] <= cut).to_numpy()
    y = df["is_fraud"].to_numpy()
    a, b = int(y[train].sum()), int(y[~train].sum())
    if min(a, b) >= MIN_POSITIVES:
        return train, "time", f"Trained up to {cut:%d %b %Y %H:%M}, tested on everything after.", None
    if y.sum() < 4:
        raise ValueError(f"only {y.sum()} frauds in the dataset; nothing meaningful can be measured")
    from sklearn.model_selection import train_test_split
    idx, _ = train_test_split(np.arange(len(df)), train_size=TRAIN_SHARE, stratify=y, random_state=SEED)
    train = np.zeros(len(df), bool)
    train[idx] = True
    warn = (f"Random split in use: a time split leaves {a} frauds for training and {b} for testing "
            f"(minimum {MIN_POSITIVES}). The model has seen the same period it is tested on, so these "
            f"results are optimistic.")
    return train, "random", "Random 70/30 split, stratified by class.", warn


def score_dataset(df, name, use_cache=True):
    features = df.attrs["features"]
    stem = CACHE / f"{name}_{_fingerprint(df, name)}"
    if use_cache and stem.with_suffix(".json").exists():
        saved, info = _read(stem), json.loads(stem.with_suffix(".json").read_text(encoding="utf-8"))
        if saved is not None:
            test = df.iloc[saved["row"].to_numpy()].reset_index(drop=True)
            test["score"] = saved["score"].to_numpy()
            return test, info

    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.inspection import permutation_importance
    from sklearn.metrics import average_precision_score, roc_auc_score
    from sklearn.preprocessing import OrdinalEncoder

    X = df[features].copy()
    cats = [c for c in features if not pd.api.types.is_numeric_dtype(X[c])]
    train, kind, split_text, warning = split(df)
    y = df["is_fraud"].to_numpy()
    if cats:
        # Fitted on training rows only; a category first seen later becomes
        # "unknown", which is what production would face.
        enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan,
                             encoded_missing_value=np.nan)
        X[cats] = X[cats].astype(object).where(X[cats].notna(), np.nan)
        enc.fit(X.loc[train, cats])
        X = X.drop(columns=cats).join(pd.DataFrame(enc.transform(X[cats]), columns=cats, index=X.index))
        X = X[features]
    X = X.astype(float)

    clf = HistGradientBoostingClassifier(**PARAMS).fit(X[train], y[train])
    s, yt = clf.predict_proba(X[~train])[:, 1], y[~train]
    samp = np.random.default_rng(SEED).permutation(len(yt))[:10_000]
    imp = []
    if yt[samp].sum() > 0:
        pi = permutation_importance(clf, X[~train].iloc[samp], yt[samp], n_repeats=2,
                                    scoring="average_precision", random_state=SEED)
        imp = sorted(({"feature": f, "importance": float(v)} for f, v in
                      zip(features, pi.importances_mean)), key=lambda r: -r["importance"])
    info = {"split": kind, "split_text": split_text, "warning": warning,
            "train_rows": int(train.sum()), "train_frauds": int(y[train].sum()),
            "test_rows": int((~train).sum()), "test_frauds": int(yt.sum()),
            "n_features": len(features), "categorical": cats,
            "pr_auc": float(average_precision_score(yt, s)), "roc_auc": float(roc_auc_score(yt, s)),
            "base_rate": float(yt.mean()), "importance": imp, "params": PARAMS}

    CACHE.mkdir(parents=True, exist_ok=True)
    _save(pd.DataFrame({"row": np.flatnonzero(~train), "score": s}), stem)
    # Written last: its presence marks the cache entry as complete.
    stem.with_suffix(".json").write_text(json.dumps(info), encoding="utf-8")
    test = df[~train].reset_index(drop=True)
    test["score"] = s
    return test, info


def at_volume(y_sorted, amt_sorted, n):
    """Outcome of reviewing the n highest-scored payments (arrays score-sorted)."""
    caught, total = int(y_sorted[:n].sum()), int(y_sorted.sum())
    value, stopped = float((amt_sorted * y_sorted).sum()), float((amt_sorted[:n] * y_sorted[:n]).sum())
    return {"alerts": n, "caught": caught, "false_pos": n - caught, "missed": total - caught,
            "precision": caught / n if n else 0.0, "recall": caught / total if total else 0.0,
            "stopped": stopped, "lost": value - stopped}
