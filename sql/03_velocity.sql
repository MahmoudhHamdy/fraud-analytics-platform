-- Payment bursts, found as "gaps and islands": LAG() gives the gap to the
-- customer's previous payment, a gap over 30 minutes starts a new burst, and a
-- running SUM of those starts numbers the bursts.
WITH gaps AS (
    SELECT customer_id, transaction_id, transaction_time, amount, is_fraud, fraud_type,
           (julianday(transaction_time)
            - julianday(LAG(transaction_time) OVER w)) * 1440.0 AS gap_min
    FROM transactions
    WINDOW w AS (PARTITION BY customer_id ORDER BY transaction_time, transaction_id)
),
numbered AS (
    SELECT *,
           SUM(CASE WHEN gap_min IS NULL OR gap_min > 30 THEN 1 ELSE 0 END)
               OVER (PARTITION BY customer_id ORDER BY transaction_time, transaction_id
                     ROWS UNBOUNDED PRECEDING) AS burst_no
    FROM gaps
),
sized AS (
    SELECT *,
           COUNT(*)     OVER b AS payments,
           ROW_NUMBER() OVER (PARTITION BY customer_id, burst_no
                              ORDER BY transaction_time, transaction_id) AS seq
    FROM numbered
    WINDOW b AS (PARTITION BY customer_id, burst_no)
)
SELECT customer_id,
       MIN(transaction_time)                                    AS burst_start,
       payments,
       -- the first row's gap belongs to the previous burst
       ROUND(AVG(CASE WHEN seq > 1 THEN gap_min END), 2)        AS avg_gap_min,
       ROUND(AVG(amount), 2)                                    AS avg_amount,
       ROUND(SUM(amount), 2)                                    AS total_value,
       -- probes then cash-out: the closing payment dwarfs the opening one
       ROUND(MAX(CASE WHEN seq = payments THEN amount END)
             / MAX(CASE WHEN seq = 1 THEN amount END), 1)       AS last_to_first_ratio,
       SUM(is_fraud)                                            AS fraud_payments,
       COALESCE(MAX(CASE WHEN is_fraud = 1 THEN fraud_type END), 'none') AS typology
FROM sized
WHERE payments >= 5
GROUP BY customer_id, burst_no, payments
ORDER BY payments DESC, avg_gap_min;
