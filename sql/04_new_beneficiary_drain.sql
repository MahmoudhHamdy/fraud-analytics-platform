-- Payments to a payee at most one day old, far above the customer's own norm.
-- The frame ends at 1 PRECEDING so a payment never inflates its own baseline.
WITH history AS (
    SELECT t.*,
           AVG(amount) OVER w AS avg_before,
           COUNT(*)    OVER w AS n_before
    FROM transactions t
    WINDOW w AS (PARTITION BY customer_id ORDER BY transaction_time, transaction_id
                 ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)
)
SELECT h.transaction_id,
       h.customer_id,
       c.segment,
       h.transaction_time,
       ROUND(h.amount, 2)                              AS amount,
       ROUND(h.avg_before, 2)                          AS customer_avg_before,
       ROUND(h.amount / h.avg_before, 1)               AS times_normal,
       ROUND(h.amount / c.monthly_income, 2)           AS share_of_monthly_income,
       h.beneficiary_id,
       h.beneficiary_age_days,
       h.is_fraud,
       h.fraud_type
FROM history h
JOIN customers c ON c.customer_id = h.customer_id
WHERE h.beneficiary_age_days <= 1
  AND h.n_before >= 3                 -- fewer than 3 prior payments is not a baseline
  AND h.amount >= 5 * h.avg_before
ORDER BY times_normal DESC;
