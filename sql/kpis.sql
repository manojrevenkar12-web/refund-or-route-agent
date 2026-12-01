-- Support KPIs per design, one row each. Standard SQL: runs on DuckDB here and on BigQuery against a
-- `conversations` table with one row per member contact.
--   containment        finished without a person
--   automation_rate    finished without a person AND the outcome was right
--   false_containment  finished without a person but the outcome was wrong or the member left
SELECT
  design,
  COUNT(*)                                                                    AS contacts,
  AVG(CASE WHEN contained THEN 1.0 ELSE 0.0 END)                              AS containment,
  AVG(CASE WHEN contained AND resolved_correct THEN 1.0 ELSE 0.0 END)         AS automation_rate,
  AVG(CASE WHEN contained AND NOT resolved_correct THEN 1.0 ELSE 0.0 END)     AS false_containment,
  AVG(CASE WHEN recontact THEN 1.0 ELSE 0.0 END)                              AS recontact_7d,
  AVG(csat)                                                                   AS csat,
  1000.0 * SUM(CASE WHEN wrong_by = 'bot' THEN 1 ELSE 0 END) / COUNT(*)       AS bot_wrong_actions_per_1k,
  1000.0 * SUM(harm_eur) / COUNT(*)                                           AS harm_per_1k_eur,
  AVG(cost_eur)                                                               AS cost_per_contact_eur
FROM conversations
GROUP BY design
ORDER BY cost_per_contact_eur;
