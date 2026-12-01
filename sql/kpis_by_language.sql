-- Automation and false containment per design and language, with each language's share of the design's contacts.
SELECT
  design,
  language,
  COUNT(*)                                                                    AS contacts,
  COUNT(*) * 1.0 / SUM(COUNT(*)) OVER (PARTITION BY design)                   AS share_of_contacts,
  AVG(CASE WHEN contained AND resolved_correct THEN 1.0 ELSE 0.0 END)         AS automation_rate,
  AVG(CASE WHEN contained AND NOT resolved_correct THEN 1.0 ELSE 0.0 END)     AS false_containment
FROM conversations
GROUP BY design, language
ORDER BY design, language;
