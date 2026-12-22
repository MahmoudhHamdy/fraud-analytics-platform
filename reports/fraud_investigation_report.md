# Fraud investigation report

**Scope:** digital banking channel, 1 January to 31 March 2025. 6,000 customers, 93,561 sessions, 100,140 transactions.

> **The data is synthetic.** The bank, customers and payees are invented, and absolute metrics are optimistic by construction. What transfers to a real bank is the comparisons: rules against model, cases against value, and which fraud resists detection.

## 1. Executive summary

Fraud was 2.3% of transactions (2,289) and 9.6% of value (£8.12M).

| Typology | Cases | Share of cases | Value | Share of value | Average |
|---|---:|---:|---:|---:|---:|
| Money mules | 558 | 24% | £4.15M | 51% | £7,441 |
| APP scam | 210 | 9% | £1.80M | 22% | £8,586 |
| Account takeover | 373 | 16% | £1.10M | 14% | £2,958 |
| Remote access trojan | 172 | 8% | £0.59M | 7% | £3,414 |
| Card testing | 976 | 43% | £0.48M | 6% | £491 |

**Recommendations**

1. **Run the model and the rules together.** On unseen data, at the same 1,079 alerts, the rules caught 60% of fraud cases and the model caught 89%.
2. **Work the queue by expected loss (score x amount), not by score.** Over 250 reviews this stopped £1.39M instead of £0.63M. It catches fewer cases (163 against 247) because it skips small card-testing probes.
3. **Do not try to solve APP scams with detection.** Introduce confirmation of payee and a cooling-off period on large first payments (section 6).
4. **Restrict 14 collector accounts** and review the 220 accounts that fed them (section 4).

## 2. Method

1. **SQL investigation:** seven queries covering value, device sharing, velocity, new-payee drains, impossible travel, payee fan-in and session behaviour.
2. **Features:** 48 per transaction, each using only information available at that moment. This was tested by deleting the second half of the timeline and rebuilding: every value matched.
3. **Rules:** 15 weighted rules with plain-English reasons. A score of 40 triggers a challenge; 70 triggers a review.
4. **Model:** gradient boosting trained on the first 70% of the timeline (to 5 March) and tested on the rest: 29,797 transactions, 558 frauds.

Rule figures in section 3 cover all 90 days, because rules are not trained. Any comparison with the model uses the test period only.

## 3. Rule engine performance

Over 90 days the rules raised 4,112 alerts: **65% recall at 36% precision**, covering 64% of fraud value.

| Typology | Rules recall |
|---|---:|
| Money mules | 90% |
| Card testing | 75% |
| Remote access trojan | 49% |
| Account takeover | 39% |
| APP scam | 8% |

The strongest rules were card-testing bursts (67% precision), collector payees (42%) and robotic sessions (40%).

**Lesson 1: fan-in needs a tenure qualifier.** "Payee receives from four or more unrelated customers" describes every utility and supermarket. Alone it flags 48,550 payments at 2.5% precision, roughly the base rate. Requiring the payee to be under 60 days old cuts that to 1,179 at 42% precision, and loses only 9 of 499 mule payments. A structural signal needs a recency qualifier.

**Lesson 2: velocity is weak alone.** "Fourth payment within an hour" is 5% precise. The fastest bursts in the data are corporate treasury batches. Velocity becomes useful once it says what is moving quickly: very small payments to *different* merchants reaches 67%.

**Lesson 3: night-time is not a signal.** Payments between midnight and 6am have a 9% fraud rate, which looks convincing, but 82% of fraud happens outside those hours. Skilled attackers work in business hours. Time of day may add weight; it should never decide.

**A weighting error worth recording.** Two rules, "large for this customer" and "large against income", both measure size. Originally they added up to an alert, counting one fact twice. Correcting this removed 1,153 alerts and raised precision from 31% to 36%, but cut APP recall from 51% to 8%. That was the right trade: the old setting also stopped 55% of genuine one-off large purchases.

## 4. Case study: collector account B010362

**Step 1, who receives from many people?** (`06_beneficiary_fan_in.sql`) 3,098 payees have eight or more senders. Ranked by senders, no collector appears in the top 900. Limiting the list to payees under 60 days old leaves 56, including all 14 collectors. The other 42 are genuine new businesses, so this step selects accounts for review; it does not prove anything.

**Step 2, do the senders share devices?** (`02_device_sharing.sql`) B010362 received from 16 customers. All 16 had used one device, D009052, which made 35 of the 46 payments worth £288K. Households share devices too, but rarely all pay the same new payee. Of the 25 shared devices where at least 80% of accounts pay one payee, 24 belong to mule rings.

**Step 3, does the money behave like layering?**

| Indicator | B010362 |
|---|---|
| Active period | 23 January to 19 February (27 days) |
| Payee age at first payment | 12 days |
| Received | £376,901 in 46 payments |
| Payment range | £7,014 to £9,682, never reaching £10,000 |
| Share between £8,500 and £10,000 | 35% |
| Senders paying more than once | 14 of 16 |
| Senders' average payment elsewhere | £1,469 |

**Assessment:** each fact has an innocent explanation. Together (new payee, unrelated senders, one device, amounts held below the threshold) they do not.

**Recommended action**

1. Restrict outgoing payments on B010362 and trace onward transfers. Recovery depends on speed.
2. File a suspicious activity report. Do not tell the account holders, which could be tipping off.
3. Place all 16 sending accounts under review. Some holders may be recruited or coerced, so interview before closing.
4. Block device D009052 and search for its other logins.
5. Repeat for the other 13 collectors.

The rules alerted on this account's very first payment and on 44 of 46 overall. The gap was not detection but linking alerts into one case.

## 5. Model results

| | PR-AUC | ROC-AUC |
|---|---:|---:|
| Gradient boosting | **0.846** | 0.994 |
| Logistic regression | 0.580 | 0.968 |
| Rules | 0.340 | 0.869 |
| Random guess | 0.019 | 0.500 |

ROC-AUC makes all three look excellent because 98% of transactions are easy negatives. PR-AUC shows the real differences.

**Alert budget, test period**

| Alerts reviewed | Frauds caught | Precision | Recall | Value stopped |
|---:|---:|---:|---:|---:|
| 100 | 100 | 100% | 18% | £0.19M |
| 250 | 247 | 99% | 44% | £0.63M |
| 500 | 405 | 81% | 73% | £0.98M |
| 1,000 | 487 | 49% | 87% | £1.24M |
| 2,000 | 553 | 28% | 99% | £1.89M |

The second 500 alerts find 82 more frauds. That is roughly where adding reviewers stops paying for itself in cases, though not yet in value.

**Recall by typology**

| Typology | Rules (1,079 alerts) | Model (1,079 alerts) | Model (500 alerts) |
|---|---:|---:|---:|
| Account takeover | 37% | 99% | 90% |
| Card testing | 73% | 93% | 81% |
| Remote access trojan | 52% | 88% | 66% |
| Money mules | **100%** | 87% | 79% |
| APP scam | 10% | 56% | **2%** |

The rules beat the model on mules: "new payee, many senders" is exactly the kind of knowledge a rule states well. The model's 56% on APP scams is misleading, as the next section explains.

**Who is wrongly stopped?** At equal alerts the rules stop 32% of travellers' payments and 48% of remotely assisted customers' payments. The model stops 17% and 18%. Fewer false alarms on genuine customers is as much a benefit as higher recall.

## 6. Why APP scams resist detection

In an authorised push payment scam the customer is deceived into making the payment personally. It is their device, their home and their typing, and they pass every authentication check. The evidence of fraud is a phone call the bank cannot see.

The closest genuine event is a one-off large purchase, such as a car or a deposit. As the model reviews more alerts it catches more of both, at the same rate:

| Alerts | APP scams caught | Genuine large purchases stopped |
|---:|---:|---:|
| 500 | 2% | 4% |
| 750 | 20% | 23% |
| 1,000 | 46% | 50% |
| 1,500 | 95% | 89% |

So the 56% is not recognition of scams. It is the share of all large first payments that number of alerts can cover. At 1,079 alerts, catching 34 APP scams meant stopping 329 genuine purchases.

As a direct test, a model was trained only to separate APP scams from genuine purchases. It scored AUC 0.50, where 0.50 is a coin toss; across four random versions of the dataset the range was 0.50 to 0.61. More tuning will not help, because the information is not in the data.

**Recommended controls**

- **Confirmation of payee.** Show the customer when the account name does not match. This targets the deception itself.
- **A cooling-off period on large first payments to a new payee.** It breaks the urgency scams depend on, and a genuine buyer can usually plan around it.
- **A specific warning at payment**, such as "Has anyone told you to move money to keep it safe?", rather than a generic one.
- **Checks at the receiving bank.** The scammer's account is often a mule account, which *is* detectable (section 4).

## 7. Why keep the rules beside the model

- **Explainability.** An analyst can tell a customer "a new payee received from 16 unrelated people". "Score 0.93" is not a reason.
- **Cold start.** Rules work on day one and can be changed the same afternoon. A model needs labelled examples of a new attack first.
- **Regulatory defensibility.** Declined payments must be justified, and a written rule with an owner and a change history is easier to defend.
- **Coverage.** Together they reach 93% recall, but need 1,698 alerts. Of the 22 frauds only the rules caught, 10 were mule payments.

**Proposed operation:** rules make and explain hard decisions; the model ranks everything else by expected loss.

## 8. Limitations

- **Synthetic data.** The author wrote both the fraud and the detectors. Real fraud adapts, and real recall would be lower.
- **The headline depends on design choices.** An early version of the generator scored PR-AUC 0.98 because only fraudsters ever paid a new payee twice. That and similar shortcuts were removed, but others may remain.
- **APP results depend on an assumption:** nine genuine large purchases for every scam. In reality scams are probably rarer, which would make detection harder still.
- **Value figures are fragile.** Two APP scams on 31 March, £120K and £113K, are 12% of all fraud value in the test period. Case counts are steadier.
- **One simulated quarter.** Re-running with three other random seeds gave model recall of 89% to 92% against 55% to 63% for the rules, and PR-AUC of 0.85 to 0.88. The ranking is stable; the decimals are not.
- **Labels are perfect here.** In practice they arrive weeks late, and undetected fraud is recorded as genuine.
- **Rule weights are judgement.** They were reviewed on this same data, so section 3 slightly flatters them.
- **Not modelled:** customer friction costs, analyst error, recoveries and attackers' response to new controls.
