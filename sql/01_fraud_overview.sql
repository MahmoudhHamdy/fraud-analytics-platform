-- Which fraud typology costs the most, and is that the one that happens most?
-- Volume rank and value rank are shown side by side because they disagree, and
-- that disagreement decides how the review queue should be ordered.
WITH fraud AS (
    SELECT fraud_type, customer_id, amount
    FROM transactions
    WHERE is_fraud = 1
),
by_type AS (
    SELECT fraud_type,
           COUNT(*)                    AS cases,
           COUNT(DISTINCT customer_id) AS customers,
           SUM(amount)                 AS value,
           AVG(amount)                 AS avg_amount,
           MAX(amount)                 AS largest
    FROM fraud
    GROUP BY fraud_type
)
SELECT fraud_type,
       cases,
       customers,
       ROUND(value, 2)                                   AS fraud_value,
       ROUND(avg_amount, 2)                              AS avg_amount,
       ROUND(largest, 2)                                 AS largest,
       ROUND(100.0 * cases / SUM(cases) OVER (), 1)      AS pct_of_cases,
       ROUND(100.0 * value / SUM(value) OVER (), 1)      AS pct_of_value,
       RANK() OVER (ORDER BY cases DESC)                 AS rank_by_cases,
       RANK() OVER (ORDER BY value DESC)                 AS rank_by_value
FROM by_type
ORDER BY fraud_value DESC;
