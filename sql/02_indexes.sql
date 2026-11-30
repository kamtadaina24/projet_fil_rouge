
-- ============================================
-- PAYSIM - INDEX POSTGRESQL
-- Phase 2 : optimisation des requetes
-- ============================================

-- Recherche des transactions par compte emetteur
CREATE INDEX IF NOT EXISTS idx_transactions_origin
ON transactions (origin_account_id);

-- Recherche des transactions par compte destinataire
CREATE INDEX IF NOT EXISTS idx_transactions_destination
ON transactions (destination_account_id);

-- Analyse chronologique des transactions PaySim
CREATE INDEX IF NOT EXISTS idx_transactions_step
ON transactions (step);

-- Recherche des alertes associees a une transaction
CREATE INDEX IF NOT EXISTS idx_alertes_transaction
ON alertes (transaction_id);

-- Historique des decisions pour une alerte
CREATE INDEX IF NOT EXISTS idx_decisions_alerte_date
ON decisions_analyste (alert_id, decided_at DESC, decision_id DESC);
