-- Automated versus human session behaviour, one row per behavioural profile.
-- The api channel is split out because a treasury batch is SUPPOSED to look
-- like a machine: the same telemetry means different things in each channel.
WITH profiled AS (
    SELECT session_id, channel, typing_speed_cps, mouse_entropy, session_duration_s,
           is_remote_access_tool,
           CASE WHEN mouse_entropy < 0.30 AND typing_speed_cps > 9 THEN 'robotic (both signals)'
                WHEN mouse_entropy < 0.30 THEN 'low mouse entropy only'
                WHEN typing_speed_cps > 9 THEN 'fast typing only'
                ELSE 'human' END AS profile
    FROM sessions
    WHERE login_outcome = 'success'
),
session_tx AS (
    SELECT session_id,
           COUNT(*)      AS payments,
           SUM(is_fraud) AS fraud_payments,
           SUM(CASE WHEN is_fraud = 1 THEN amount ELSE 0 END) AS fraud_value,
           MAX(CASE WHEN is_fraud = 1 THEN fraud_type END)    AS typology
    FROM transactions
    GROUP BY session_id
),
joined AS (
    SELECT p.*, CASE WHEN p.channel = 'api' THEN 'api' ELSE 'app or web' END AS channel_group,
           COALESCE(t.payments, 0)       AS payments,
           COALESCE(t.fraud_payments, 0) AS fraud_payments,
           COALESCE(t.fraud_value, 0)    AS fraud_value,
           t.typology
    FROM profiled p
    LEFT JOIN session_tx t ON t.session_id = p.session_id
)
SELECT channel_group,
       profile,
       COUNT(*)                                                       AS sessions,
       ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2)             AS pct_of_sessions,
       ROUND(AVG(typing_speed_cps), 1)                                AS avg_typing_cps,
       ROUND(AVG(mouse_entropy), 2)                                   AS avg_mouse_entropy,
       ROUND(AVG(session_duration_s))                                 AS avg_duration_s,
       SUM(is_remote_access_tool)                                     AS remote_tool_sessions,
       SUM(CASE WHEN fraud_payments > 0 THEN 1 ELSE 0 END)            AS fraud_sessions,
       ROUND(100.0 * AVG(CASE WHEN fraud_payments > 0 THEN 1.0 ELSE 0 END), 2)
                                                                      AS session_fraud_rate_pct,
       ROUND(SUM(fraud_value), 2)                                     AS fraud_value,
       GROUP_CONCAT(DISTINCT typology)                                AS typologies_seen
FROM joined
GROUP BY channel_group, profile
ORDER BY session_fraud_rate_pct DESC;
