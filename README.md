# Fraud analytics platform

**[Open the live dashboard](https://fraud-analytics-platform.onrender.com/)** (Python, Dash, Plotly) | [Read the investigation report](reports/fraud_investigation_report.md)

The free server sleeps when idle, so the first visit can take a minute or two. A [static version](https://mahmoudhhamdy.github.io/fraud-analytics-platform/) opens instantly.

End-to-end fraud detection for a simulated digital bank: data generation, SQL investigation, a rule engine, a model, a static dashboard and an interactive console.

**All data is synthetic, so absolute metrics are optimistic by construction. The comparisons are what transfer.**

## The problem

A bank can review only so many payments a day. The useful question is not "how accurate is the model?" but "given 500 reviews, which 500, and what do we still miss?"

## Headline results

Test period: the last 30% of the timeline, 558 frauds in 29,797 payments.

| At the same 1,079 alerts | Recall | Precision |
|---|---:|---:|
| 15 weighted rules | 60% | 31% |
| Gradient boosting | 89% | 46% |

1. **Keep both.** The model ranks better. The rules explain decisions, work without training data, and still beat the model on mule rings.
2. **Rank by money, not by risk score.** Card testing is 43% of cases and 6% of value. Over 250 reviews, ranking by expected loss stops £1.39M against £0.63M.
3. **APP scams resist detection.** The customer makes the payment personally, so scams and genuine large purchases look alike: at 1,000 alerts the model catches 46% of scams and stops 50% of genuine purchases. The right controls are confirmation of payee and a cooling-off period.

Across four random seeds, model recall was 89% to 92% and rules recall 55% to 63%.

Full analysis: [reports/fraud_investigation_report.md](reports/fraud_investigation_report.md)

## Three decisions that keep the data honest

Most synthetic fraud data gives a ROC-AUC of 1.0, which proves nothing.

1. **Genuine customers who look guilty.** Travellers, people helped over remote desktop, SME payroll, one-off large purchases, treasury batches, runs of tiny payments and newly opened letting agents, all labelled genuine.
2. **Attackers of varying skill.** Each attack draws a skill score from Beta(2.2, 2.2), from a 3am brute-force login to a patient intruder in business hours.
3. **Legitimate structure that mimics fraud.** Shared family devices, utilities with thousands of senders, and about 13% of genuine payments going to someone new.

Two automatic checks enforce this. Stage 1 fails if any single signal is too predictive. Stage 3 fails if a simple *combination* isolates a fraud type. The second exists because an early version passed the first and still scored PR-AUC 0.98.

## Technical notes

- **Point-in-time features.** Every history feature excludes the current row and everything after it. Stage 3 proves it by rebuilding from truncated data.
- **Time-based split.** A random split would let the model learn from attacks that had not happened yet.
- **PR-AUC over ROC-AUC.** At a 2% fraud rate, ROC-AUC flatters everything: the rules score 0.87 on ROC-AUC and 0.34 on PR-AUC.
- **Alert budget.** Results are given per number of reviews, the constraint a fraud team works under.
- **Expected-loss ranking.** The queue is ordered by score x amount.

## Run it

Built and tested on Python 3.14 (Windows). No GPU, no downloads. The pipeline takes about a minute.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
./run_all.sh                       # Windows: run it from Git Bash
python dash_app/app.py             # then open http://127.0.0.1:8050
```

The static dashboard is `outputs/dashboard.html`: one file, no scripts, safe to email.

## Layout

| Path | Contents |
|---|---|
| `src/01_generate_data.py` | Customers, devices, sessions, transactions, five fraud types |
| `src/02_build_warehouse.py`, `sql/` | SQLite warehouse and seven analyst queries |
| `src/03_features.py` | 48 point-in-time features and two leakage checks |
| `src/04_rules_engine.py` | 15 weighted rules with plain-English reasons |
| `src/05_ml_model.py` | Models, alert budget, recall by typology, error analysis |
| `src/06_dashboard.py` | Static dashboard in hand-written SVG |
| `dash_app/` | Interactive console with adapters for four Kaggle datasets ([README](dash_app/README.md)) |
| `reports/` | Investigation report |
| `data/`, `outputs/` | Generated; `data/` is not committed |

`data/scenario_key.csv` records which lookalike each genuine payment came from. It is used only to analyse errors, never as a feature.

## With real data I would

- Expect lower numbers, and handle labels that arrive weeks late.
- Track customer friction (wrongly stopped payments per 1,000 customers) beside recall.
- Calibrate scores and monitor drift, since expected loss is only as good as the probability in it.
- Add graph features: the mule case is solved by linking accounts, not by scoring payments.
- Test rule changes in shadow mode before they affect customers.
- Measure confirmation of payee with a controlled rollout instead of building a better APP model.
