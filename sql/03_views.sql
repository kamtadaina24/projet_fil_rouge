CREATE OR REPLACE VIEW v_alertes_statut AS
SELECT
    a.alert_id,
    a.transaction_id,
    t.transaction_type,
    t.amount,
    t.origin_account_id,
    t.destination_account_id,
    a.risk_score,
    a.decision_threshold,
    a.model_version,
    a.created_at,
    COALESCE(d.decision, 'PENDING') AS status,
    d.analyst_id,
    d.decided_at
FROM alertes a
JOIN transactions t ON t.transaction_id = a.transaction_id
LEFT JOIN LATERAL (
    SELECT decision, analyst_id, decided_at
    FROM decisions_analyste
    WHERE alert_id = a.alert_id
    ORDER BY decided_at DESC, decision_id DESC
    LIMIT 1
) d ON TRUE;

-- 2. Indicateurs de pilotage par version de modele.
-- La precision observee ne compte que les alertes tranchees par un analyste :
-- CONFIRMED_FRAUD / (CONFIRMED_FRAUD + FALSE_POSITIVE).
CREATE OR REPLACE VIEW v_kpi_alertes AS
SELECT
    model_version,
    COUNT(*)                                                AS alertes_total,
    COUNT(*) FILTER (WHERE status = 'PENDING')              AS en_attente,
    COUNT(*) FILTER (WHERE status = 'NEEDS_REVIEW')         AS a_revoir,
    COUNT(*) FILTER (WHERE status = 'CONFIRMED_FRAUD')      AS fraudes_confirmees,
    COUNT(*) FILTER (WHERE status = 'FALSE_POSITIVE')       AS fausses_alertes,
    ROUND(
        COUNT(*) FILTER (WHERE status = 'CONFIRMED_FRAUD')::NUMERIC
        / NULLIF(COUNT(*) FILTER (
            WHERE status IN ('CONFIRMED_FRAUD', 'FALSE_POSITIVE')), 0),
        4
    )                                                       AS precision_observee,
    ROUND(AVG(risk_score), 4)                               AS score_moyen
FROM v_alertes_statut
GROUP BY model_version;

-- 3. Fraudes historiques par type de transaction (donnees PaySim chargees par l'ETL).
CREATE OR REPLACE VIEW v_fraude_par_type AS
SELECT
    transaction_type,
    COUNT(*)                                          AS transactions,
    COUNT(*) FILTER (WHERE is_fraud)                  AS fraudes,
    ROUND(
        COUNT(*) FILTER (WHERE is_fraud)::NUMERIC / COUNT(*), 6
    )                                                 AS taux_fraude,
    COALESCE(SUM(amount) FILTER (WHERE is_fraud), 0)  AS montant_fraude
FROM transactions
WHERE source_type = 'batch'
GROUP BY transaction_type;

-- 4. Evolution du taux de fraude dans le temps (1 step PaySim = 1 heure simulee).
-- Sert de signal de derive : le taux d'entree varie beaucoup selon la periode.
CREATE OR REPLACE VIEW v_fraude_par_jour AS
SELECT
    (step - 1) / 24 + 1                               AS jour,
    COUNT(*)                                          AS transactions,
    COUNT(*) FILTER (WHERE is_fraud)                  AS fraudes,
    ROUND(
        COUNT(*) FILTER (WHERE is_fraud)::NUMERIC / COUNT(*), 6
    )                                                 AS taux_fraude
FROM transactions
WHERE source_type = 'batch'
GROUP BY (step - 1) / 24 + 1;
