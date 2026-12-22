-- Collector-account detection. Ranking on senders alone returns utility
-- companies; requiring the payee to be young removes them. Both verdicts are in
-- the output so the effect of the tenure qualifier can be counted.
WITH payee AS (
    SELECT beneficiary_id,
           COUNT(DISTINCT customer_id)  AS senders,
           COUNT(*)                     AS payments,
           SUM(amount)                  AS received,
           AVG(amount)                  AS avg_amount,
           MIN(beneficiary_age_days)    AS age_at_first_payment,
           AVG(CASE WHEN amount >= 8500 AND amount < 10000 THEN 1.0 ELSE 0 END) AS share_near_10k,
           julianday(MAX(transaction_time)) - julianday(MIN(transaction_time))  AS active_days,
           SUM(is_fraud)                AS fraud_payments,
           MAX(CASE WHEN is_fraud = 1 THEN fraud_type END) AS typology
    FROM transactions
    GROUP BY beneficiary_id
    HAVING COUNT(DISTINCT customer_id) >= 8
)
SELECT beneficiary_id, senders, payments,
       ROUND(received, 2)               AS received,
       ROUND(avg_amount, 2)             AS avg_amount,
       age_at_first_payment,
       ROUND(share_near_10k, 2)         AS share_near_10k,
       ROUND(active_days, 1)            AS active_days,
       RANK() OVER (ORDER BY senders DESC) AS rank_by_senders,
       CASE WHEN age_at_first_payment <= 60 THEN 1 ELSE 0 END AS is_recent_payee,
       fraud_payments,
       COALESCE(typology, 'none')       AS typology
FROM payee
ORDER BY is_recent_payee DESC, avg_amount DESC;
