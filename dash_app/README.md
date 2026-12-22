# Fraud console

An interactive view of one dataset at a time: overview, rules against model, alert queue, threshold simulator and model.

```bash
python dash_app/app.py                       # synthetic data; run stages 1 and 3 first
python dash_app/app.py --dataset paysim
```

| Option | Meaning |
|---|---|
| `--dataset` | `synthetic` (default), `paysim`, `ieee`, `ecommerce`, `creditcard` |
| `--port`, `--host` | Default `127.0.0.1:8050`, reachable from this computer only |
| `--no-cache` | Retrain instead of reusing scores in `data/cache/` |
| `--debug` | Dash debug mode |

The first start trains a model; later starts reuse it. The cache refreshes itself when the data changes.

## Tabs

- **Overview:** the full dataset.
- **Rules v model:** the pipeline's comparison of rules and model (synthetic data only).
- **Alert queue:** held-out payments ranked by expected loss. Click a row for the case and its unusual features.
- **Threshold simulator:** choose the share of payments to review and see precision, recall, value and analyst hours change.
- **Model:** precision-recall curve, score distribution, feature importance and run settings.

## Kaggle datasets

Files go in `data/external/<dataset>/`. If one is missing, the app names it and prints the download command.

| Dataset | Source | Derived signals |
|---|---|---|
| `paysim` | `ealaxi/paysim1` | Whether the transfer empties the account; whether balances reconcile |
| `ieee` | `ieee-fraud-detection` (competition) | Email mismatch, amount against the card's earlier payments |
| `ecommerce` | `vbinh002/fraud-ecommerce` | Seconds from signup to purchase; earlier accounts on the device |
| `creditcard` | `mlg-ulb/creditcardfraud` | None: features are anonymised and there is no account id |

**These adapters have been tested on fixtures that copy each file's columns and types, not on the real downloads.** Files over 400,000 rows are sampled at random, which preserves the fraud rate.

If a time split leaves too few frauds on either side, the app uses a random split and shows a warning, because that makes results look better than they are.

## Test and deploy

```bash
python dash_app/test_adapters.py
FRAUD_DATASET=synthetic gunicorn --chdir dash_app app:server     # Linux or macOS
```

`render.yaml` in the project root deploys the synthetic demo to [Render](https://render.com)'s free plan. The build generates the data and trains the model, so nothing large is stored in Git. Free servers sleep after 15 idle minutes, and the next visit then takes a minute or so to load.

The console has no login. Put it behind authentication before using real customer data.

## Add a dataset

Write a loader in `adapters.py` that returns the shared schema, list the columns the model may use, and register it in `ADAPTERS`. Then add a fixture to `test_adapters.py`.
