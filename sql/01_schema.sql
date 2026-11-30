BEGIN;

-- 1. Referentiel des comptes PaySim
CREATE TABLE IF NOT EXISTS comptes (
    account_id VARCHAR(30) PRIMARY KEY,
    account_type VARCHAR(10) NOT NULL,
    first_seen_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    CONSTRAINT chk_account_type
        CHECK (account_type IN ('CUSTOMER', 'MERCHANT')),
    CONSTRAINT chk_account_prefix
        CHECK (
            (account_type = 'CUSTOMER' AND account_id LIKE 'C%')
            OR
            (account_type = 'MERCHANT' AND account_id LIKE 'M%')
        )
);

-- 2. Transactions historiques (batch) et transactions API
CREATE TABLE IF NOT EXISTS transactions (
    transaction_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    -- PaySim : heure simulee, facultative pour l'API
    step INTEGER,
    transaction_type VARCHAR(20) NOT NULL,
    amount NUMERIC(20, 2) NOT NULL,

    origin_account_id VARCHAR(30) NOT NULL
        REFERENCES comptes(account_id),
    destination_account_id VARCHAR(30) NOT NULL
        REFERENCES comptes(account_id),

    -- Soldes connus avant la transaction : necessaires au scoring retenu
    oldbalance_orig NUMERIC(20, 2) NOT NULL,
    oldbalance_dest NUMERIC(20, 2) NOT NULL,

    -- Soldes apres la transaction : indisponibles lors d'un scoring prealable
    newbalance_orig NUMERIC(20, 2),
    newbalance_dest NUMERIC(20, 2),

    -- Verite terrain et signal de regle PaySim, non utilises comme predictions
    is_fraud BOOLEAN,
    is_flagged_fraud BOOLEAN,

    source_type VARCHAR(10) NOT NULL,
    source_file VARCHAR(64),
    source_row_number BIGINT,
    external_event_id VARCHAR(100),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    CONSTRAINT chk_transaction_step CHECK (step IS NULL OR step >= 1),
    CONSTRAINT chk_transaction_type CHECK (
        transaction_type IN (
            'PAYMENT', 'TRANSFER', 'CASH_OUT', 'CASH_IN', 'DEBIT'
        )
    ),
    -- Les montants nuls sont permis : 16 CASH_OUT frauduleux dans PaySim
    CONSTRAINT chk_transaction_amount CHECK (amount >= 0),
    -- Perimetre du simulateur PaySim : emetteurs clients uniquement
    CONSTRAINT chk_origin_customer CHECK (origin_account_id LIKE 'C%'),
    CONSTRAINT chk_source_type CHECK (source_type IN ('batch', 'api')),

    -- Idempotence : la meme ligne du meme fichier n'est chargee qu'une fois
    CONSTRAINT uq_batch_source UNIQUE (source_file, source_row_number),
    -- Idempotence : le meme evenement API n'est enregistre qu'une fois
    CONSTRAINT uq_external_event UNIQUE (external_event_id),

    CONSTRAINT chk_source_metadata CHECK (
        (
            source_type = 'batch'
            AND step IS NOT NULL
            AND is_fraud IS NOT NULL
            AND is_flagged_fraud IS NOT NULL
            AND source_file IS NOT NULL
            AND source_file ~ '^[0-9a-f]{64}$'
            AND source_row_number IS NOT NULL
            AND source_row_number > 0
            AND external_event_id IS NULL
        )
        OR
        (
            source_type = 'api'
            AND source_file IS NULL
            AND source_row_number IS NULL
            AND external_event_id IS NOT NULL
            AND LENGTH(TRIM(external_event_id)) > 0
            -- La verite terrain est inconnue au moment de la prediction
            AND is_fraud IS NULL
        )
    )
);

-- 3. Alertes : uniquement les scores au-dessus du seuil
CREATE TABLE IF NOT EXISTS alertes (
    alert_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    transaction_id BIGINT NOT NULL REFERENCES transactions(transaction_id),
    risk_score NUMERIC(8, 6) NOT NULL,
    decision_threshold NUMERIC(8, 6) NOT NULL,
    model_version VARCHAR(50) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    CONSTRAINT chk_alert_risk_score CHECK (risk_score BETWEEN 0 AND 1),
    CONSTRAINT chk_alert_threshold_range CHECK (decision_threshold BETWEEN 0 AND 1),
    CONSTRAINT chk_alert_threshold CHECK (risk_score >= decision_threshold),
    CONSTRAINT chk_alert_model_version CHECK (LENGTH(TRIM(model_version)) > 0)
);

-- 4. Historique des decisions humaines : une alerte peut etre revue
CREATE TABLE IF NOT EXISTS decisions_analyste (
    decision_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    alert_id BIGINT NOT NULL REFERENCES alertes(alert_id),
    analyst_id VARCHAR(100) NOT NULL,
    decision VARCHAR(30) NOT NULL,
    comment TEXT,
    decided_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    CONSTRAINT chk_analyst_id CHECK (LENGTH(TRIM(analyst_id)) > 0),
    CONSTRAINT chk_analyst_decision CHECK (
        decision IN ('CONFIRMED_FRAUD', 'FALSE_POSITIVE', 'NEEDS_REVIEW')
    )
);

COMMIT;
