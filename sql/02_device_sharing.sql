-- Devices operating several unrelated accounts.
-- Sharing alone is not suspicious: family tablets and accountants do it. The
-- follow-up question is whether the accounts also pay the SAME payee, because a
-- household shares a device but rarely funnels money to one place.
WITH device_accounts AS (
    SELECT device_id,
           COUNT(DISTINCT customer_id) AS accounts,
           COUNT(*)                    AS sessions
    FROM sessions
    GROUP BY device_id
    HAVING COUNT(DISTINCT customer_id) >= 3
),
device_payee AS (
    SELECT s.device_id,
           t.beneficiary_id,
           COUNT(DISTINCT t.customer_id)  AS accounts_paying,
           SUM(t.amount)                  AS value_to_payee,
           MIN(t.beneficiary_age_days)    AS payee_age_at_first_payment
    FROM transactions t
    JOIN sessions s        ON s.session_id = t.session_id
    JOIN device_accounts d ON d.device_id = s.device_id
    GROUP BY s.device_id, t.beneficiary_id
),
top_payee AS (
    SELECT *,
           ROW_NUMBER() OVER (PARTITION BY device_id
                              ORDER BY accounts_paying DESC, value_to_payee DESC) AS rn
    FROM device_payee
),
labels AS (
    SELECT s.device_id,
           COUNT(*)        AS transactions,
           SUM(t.is_fraud) AS fraud_transactions,
           -- 'none' sorts after 'ATO', so a bare MAX(fraud_type) mislabels rows
           MAX(CASE WHEN t.is_fraud = 1 THEN t.fraud_type END) AS typology
    FROM transactions t
    JOIN sessions s        ON s.session_id = t.session_id
    JOIN device_accounts d ON d.device_id = s.device_id
    GROUP BY s.device_id
)
SELECT d.device_id,
       d.accounts,
       d.sessions,
       l.transactions,
       p.beneficiary_id                                   AS top_shared_payee,
       p.accounts_paying                                  AS accounts_paying_it,
       ROUND(1.0 * p.accounts_paying / d.accounts, 2)     AS convergence,
       p.payee_age_at_first_payment,
       ROUND(p.value_to_payee, 2)                         AS value_to_payee,
       l.fraud_transactions,
       COALESCE(l.typology, 'none')                       AS typology
FROM device_accounts d
JOIN labels l    ON l.device_id = d.device_id
JOIN top_payee p ON p.device_id = d.device_id AND p.rn = 1
ORDER BY convergence DESC, d.accounts DESC;
