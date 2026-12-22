"""
Stage 5 - gradient boosting against logistic regression, judged as a fraud team
would judge them: at a fixed number of cases analysts can actually review.

Time-based split: the first 70% of the timeline trains, the last 30% tests.
Fraud is adversarial and non-stationary, so a random split would let the model
learn from attacks that had not happened yet.

PR-AUC leads. At a 2% base rate ROC-AUC is dominated by easy true negatives and
looks excellent even for a weak model.
"""
from pathlib import Path
import importlib.util
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA, OUT = ROOT / "data", ROOT / "outputs"
SEED, TRAIN_SHARE, CHALLENGE = 42, .70, 40
BUDGETS = [100, 250, 500, 1000, 2000]

# File names start with a digit, so a plain import statement cannot reach them.
_spec = importlib.util.spec_from_file_location("features", ROOT / "src" / "03_features.py")
features = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(features)


def boosted(**kw):
    # Slow learning rate, small trees, large leaves: there are only ~1,600 frauds
    # to learn from, and deep trees would memorise individual attacks. No class
    # weighting, because the output is used for ranking and expected loss, and
    # reweighting would inflate the probabilities.
    args = dict(learning_rate=.06, max_iter=250, max_leaf_nodes=15, min_samples_leaf=40,
                l2_regularization=2.0, early_stopping=False, random_state=SEED)
    return HistGradientBoostingClassifier(**{**args, **kw})


def logistic():
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                         StandardScaler(), LogisticRegression(max_iter=2000))


def top_n(score, n):
    """Mask of the n highest scores; stable sort so ties resolve reproducibly."""
    m = np.zeros(len(score), bool)
    m[np.argsort(-score, kind="stable")[:n]] = True
    return m


def outcome(mask, y, amt):
    tp = mask & (y == 1)
    return {"alerts": int(mask.sum()), "frauds_caught": int(tp.sum()),
            "precision": tp.sum() / mask.sum(), "recall": tp.sum() / y.sum(),
            "value_stopped": amt[tp].sum(), "value_recall": amt[tp].sum() / amt[y == 1].sum()}


def app_separability(f, cols):
    """Can anything tell an APP scam from a genuine life purchase? Trained on
    those two groups only, over the full period and cross-validated, which is the
    most favourable test possible. An AUC near 0.5 means the information is not
    in the data, and no amount of tuning would find it."""
    key = pd.read_csv(DATA / "scenario_key.csv")
    d = f.merge(key, on="transaction_id")
    d = d[d["scenario"].isin(["APP", "hn_life_purchase"])]
    y = (d["scenario"] == "APP").astype(int)
    p = cross_val_predict(boosted(max_iter=80, min_samples_leaf=20), d[cols], y,
                          cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
                          method="predict_proba")[:, 1]
    return {"app": int(y.sum()), "life_purchases": int((1 - y).sum()),
            "roc_auc": float(roc_auc_score(y, p)),
            "pr_auc": float(average_precision_score(y, p)), "base_rate": float(y.mean())}


def main():
    OUT.mkdir(exist_ok=True)
    f = pd.read_csv(DATA / "features.csv", parse_dates=["transaction_time"])
    f = f.merge(pd.read_csv(DATA / "rule_scores.csv"), on="transaction_id", validate="1:1")
    # Identifiers and fraud_type live in META and never reach the model. The rule
    # score is excluded too, so the two systems stay independent.
    cols = [c for c in features.feature_columns(f) if c not in ("rule_score", "decision")]

    t0, t1 = f["transaction_time"].min(), f["transaction_time"].max()
    cut = t0 + TRAIN_SHARE * (t1 - t0)
    tr, te = f[f["transaction_time"] <= cut], f[f["transaction_time"] > cut].reset_index(drop=True)
    y, amt = te["is_fraud"].to_numpy(), te["amount"].to_numpy()
    print(f"train {len(tr):,} rows / {tr['is_fraud'].sum():,} frauds up to {cut:%Y-%m-%d}"
          f" | test {len(te):,} rows / {y.sum():,} frauds")

    gb, lr = boosted().fit(tr[cols], tr["is_fraud"]), logistic().fit(tr[cols], tr["is_fraud"])
    scores = {"gradient_boosting": gb.predict_proba(te[cols])[:, 1],
              "logistic_regression": lr.predict_proba(te[cols])[:, 1],
              "rules": te["rule_score"].to_numpy(float)}
    s = scores["gradient_boosting"]
    metrics = {k: {"pr_auc": float(average_precision_score(y, v)),
                   "roc_auc": float(roc_auc_score(y, v))} for k, v in scores.items()}
    print(f"\nrandom-guess PR-AUC = fraud rate = {y.mean():.3f}")
    print(pd.DataFrame(metrics).T.round(3).to_string())

    budget = pd.DataFrame([outcome(top_n(s, n), y, amt) for n in BUDGETS])
    budget.round(4).to_csv(OUT / "alert_budget.csv", index=False)
    print("\nALERT BUDGET (test period, model)\n" + budget.round(3).to_string(index=False))

    # Like for like: the model gets exactly as many alerts as the rules raised.
    rule_mask = te["rule_score"].to_numpy() >= CHALLENGE
    same = top_n(s, int(rule_mask.sum()))
    comp = {"rules": outcome(rule_mask, y, amt), "model_same_alerts": outcome(same, y, amt),
            "logistic_same_alerts": outcome(top_n(scores["logistic_regression"],
                                                  int(rule_mask.sum())), y, amt),
            "either": outcome(rule_mask | same, y, amt)}
    print("\nRULES v MODEL at equal review cost\n" + pd.DataFrame(comp).T.round(3).to_string())

    typ = pd.DataFrame({"fraud_type": te["fraud_type"], "amount": amt, "rules": rule_mask,
                        "model": same, "model_500": top_n(s, 500)})[y == 1]
    typ = typ.groupby("fraud_type").agg(frauds=("rules", "size"), value=("amount", "sum"),
                                        rules_recall=("rules", "mean"), model_recall=("model", "mean"),
                                        model_recall_500=("model_500", "mean")).reset_index()
    typ.round(4).to_csv(OUT / "recall_by_typology.csv", index=False)
    print("\nRECALL BY TYPOLOGY (rules and model at equal alerts; model also at 500)")
    print(typ.round(3).to_string(index=False))

    # Who is wrongly stopped? The answer key is used for error analysis only.
    sc = te[["transaction_id"]].merge(pd.read_csv(DATA / "scenario_key.csv"), on="transaction_id")
    fp = pd.DataFrame({"scenario": sc["scenario"], "rules": rule_mask, "model": same})[y == 0]
    fp = fp.groupby("scenario").agg(payments=("rules", "size"), rules_stopped=("rules", "sum"),
                                    model_stopped=("model", "sum"),
                                    rules_rate=("rules", "mean"), model_rate=("model", "mean"))
    fp.round(4).to_csv(OUT / "false_positives_by_scenario.csv")
    print("\nGENUINE PAYMENTS STOPPED, by scenario\n" + fp.round(3).to_string())

    # Finding 3 in one table. If APP recall only rises in step with the share of
    # genuine large purchases stopped, the model is choosing a volume, not
    # recognising a scam.
    life, app = (sc["scenario"] == "hn_life_purchase").to_numpy(), (sc["scenario"] == "APP").to_numpy()
    trade = []
    for n in sorted({*BUDGETS, 750, 1500, int(rule_mask.sum())}):
        m = top_n(s, n)
        trade.append({"alerts": n, "app_caught": int((m & app).sum()), "app_recall": m[app].mean(),
                      "life_purchases_stopped": int((m & life).sum()), "life_stop_rate": m[life].mean()})
    trade = pd.DataFrame(trade)
    trade.round(4).to_csv(OUT / "app_tradeoff.csv", index=False)
    print("\nAPP SCAMS v GENUINE LIFE PURCHASES, by alert volume\n" + trade.round(3).to_string(index=False))

    # Same review effort, two orderings: does ranking by money beat ranking by risk?
    order = []
    for n in BUDGETS:
        a, b = outcome(top_n(s, n), y, amt), outcome(top_n(s * amt, n), y, amt)
        order.append({"alerts": n, "value_by_score": a["value_stopped"],
                      "value_by_expected_loss": b["value_stopped"],
                      "cases_by_score": a["frauds_caught"], "cases_by_expected_loss": b["frauds_caught"]})
    order = pd.DataFrame(order)
    order.round(2).to_csv(OUT / "queue_ordering.csv", index=False)
    print("\nQUEUE ORDER: score v expected loss\n" + order.round(0).to_string(index=False))

    sep = app_separability(f, cols)
    print(f"\nAPP v life purchase, best case: ROC-AUC {sep['roc_auc']:.3f} (0.5 = coin toss), "
          f"PR-AUC {sep['pr_auc']:.3f} against base rate {sep['base_rate']:.3f}")

    # Bounded sample keeps this to seconds; scored on average precision so the
    # ranking reflects finding fraud, not confirming the obvious negatives.
    samp = te.sample(min(10_000, len(te)), random_state=SEED)
    pi = permutation_importance(gb, samp[cols], samp["is_fraud"], scoring="average_precision",
                                n_repeats=3, random_state=SEED)
    imp = pd.DataFrame({"feature": cols, "importance": pi.importances_mean,
                        "std": pi.importances_std}).sort_values("importance", ascending=False)
    imp.round(5).to_csv(OUT / "permutation_importance.csv", index=False)
    print("\nPERMUTATION IMPORTANCE (drop in PR-AUC)\n" + imp.head(12).round(4).to_string(index=False))

    te.assign(model_score=s)[["transaction_id", "transaction_time", "customer_id",
                              "beneficiary_id", "transaction_type", "amount", "beneficiary_age_days",
                              "amt_to_mean", "rule_score", "model_score", "is_fraud",
                              "fraud_type"]].to_csv(OUT / "model_scores.csv", index=False)
    pr, rc, _ = precision_recall_curve(y, s)
    keep = np.unique(np.linspace(0, len(pr) - 1, 400).astype(int))
    pd.DataFrame({"recall": rc[keep], "precision": pr[keep]}).round(4).to_csv(
        OUT / "pr_curve.csv", index=False)
    (OUT / "model_metrics.json").write_text(json.dumps({
        "train_rows": len(tr), "test_rows": len(te), "train_frauds": int(tr["is_fraud"].sum()),
        "test_frauds": int(y.sum()), "test_value_at_risk": float(amt[y == 1].sum()),
        "base_rate": float(y.mean()), "cut": f"{cut:%Y-%m-%d}", "n_features": len(cols),
        "metrics": metrics, "comparison": comp, "app_vs_life_purchase": sep,
    }, indent=2, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
