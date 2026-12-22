-- Consecutive logins implying faster-than-airliner travel (> 900 km/h).
-- Country centroids are a coarse stand-in for IP geolocation, so this only sees
-- cross-border jumps. VPN use is reported beside each hit because a VPN exit
-- node is the most common innocent explanation.
WITH geo(country, lat, lon) AS (
    VALUES ('GB', 54.0, -2.0),  ('FR', 46.6, 2.4),    ('ES', 40.3, -3.7),
           ('US', 39.8, -98.6), ('AE', 24.0, 54.0),   ('NG', 9.1, 8.7),
           ('RO', 45.9, 25.0),  ('RU', 55.8, 37.6),   ('IN', 22.4, 79.0),
           ('TH', 15.1, 101.0), ('TR', 39.0, 35.2),   ('BR', -14.2, -51.9),
           ('CN', 35.9, 104.2)
),
hops AS (
    SELECT customer_id, session_id, session_start, ip_country, is_vpn, new_device,
           LAG(ip_country)    OVER w AS prev_country,
           LAG(session_start) OVER w AS prev_start
    FROM sessions
    WINDOW w AS (PARTITION BY customer_id ORDER BY session_start, session_id)
),
distances AS (
    SELECT h.*,
           (julianday(session_start) - julianday(prev_start)) * 24.0 AS hours,
           2 * 6371 * ASIN(SQRT(
               POWER(SIN(RADIANS(b.lat - a.lat) / 2), 2)
               + COS(RADIANS(a.lat)) * COS(RADIANS(b.lat))
                 * POWER(SIN(RADIANS(b.lon - a.lon) / 2), 2))) AS km
    FROM hops h
    JOIN geo a ON a.country = h.prev_country
    JOIN geo b ON b.country = h.ip_country
    WHERE h.prev_country <> h.ip_country
),
session_fraud AS (
    SELECT session_id,
           SUM(is_fraud) AS fraud_payments,
           MAX(CASE WHEN is_fraud = 1 THEN fraud_type END) AS typology
    FROM transactions
    GROUP BY session_id
)
SELECT d.customer_id, d.session_id, d.prev_country, d.ip_country,
       d.prev_start, d.session_start,
       ROUND(d.hours, 2)                       AS hours_between,
       ROUND(d.km)                             AS km,
       -- floor at one minute so near-simultaneous logins do not divide by zero
       ROUND(d.km / MAX(d.hours, 1.0 / 60))    AS implied_kmh,
       d.is_vpn, d.new_device,
       COALESCE(f.fraud_payments, 0)           AS fraud_payments,
       COALESCE(f.typology, 'none')            AS typology
FROM distances d
LEFT JOIN session_fraud f ON f.session_id = d.session_id
WHERE d.km / MAX(d.hours, 1.0 / 60) > 900
ORDER BY implied_kmh DESC;
