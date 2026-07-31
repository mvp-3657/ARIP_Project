-- ============================================================
--  ARIP PostgreSQL Schema
--  Autonomous Research Intelligence Platform
-- ============================================================

-- Extensions
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";
CREATE EXTENSION IF NOT EXISTS "pg_trgm";  -- for fuzzy text search

-- ─── Enums ──────────────────────────────────────────────────────
CREATE TYPE paper_status AS ENUM (
    'uploaded', 'extracting', 'building_kg', 'indexing', 'completed', 'failed'
);

CREATE TYPE entity_type AS ENUM (
    'METHOD', 'DATASET', 'METRIC', 'RESULT', 'DOMAIN', 'LIMITATION', 'CONCEPT'
);

CREATE TYPE relation_type AS ENUM (
    'USES_METHOD', 'EVALUATES_ON', 'ACHIEVES_RESULT', 'HAS_LIMITATION',
    'EXTENDS', 'OUTPERFORMS', 'APPLIED_TO', 'RELATED_TO', 'CITES'
);

CREATE TYPE agent_type AS ENUM (
    'literature_miner', 'kg_builder', 'gap_finder',
    'hypothesis_generator', 'reviewer', 'proposal_generator'
);

CREATE TYPE agent_status AS ENUM (
    'pending', 'running', 'completed', 'failed', 'cancelled'
);

CREATE TYPE gap_status AS ENUM (
    'detected', 'investigating', 'confirmed', 'addressed', 'invalid'
);

CREATE TYPE llm_provider AS ENUM ('openai', 'gemini', 'ollama');

-- ─── Papers ─────────────────────────────────────────────────────
CREATE TABLE papers (
    id              UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    title           TEXT,
    authors         JSONB DEFAULT '[]'::jsonb,       -- [{name, affiliation}]
    abstract        TEXT,
    year            INTEGER,
    domain          TEXT,
    keywords        TEXT[] DEFAULT '{}',
    pdf_path        TEXT NOT NULL,
    pdf_hash        TEXT,                             -- sha256 for dedup
    page_count      INTEGER,
    processing_status paper_status DEFAULT 'uploaded',
    error_message   TEXT,
    neo4j_node_id   TEXT,                             -- Neo4j internal ID
    upload_at       TIMESTAMPTZ DEFAULT NOW(),
    updated_at      TIMESTAMPTZ DEFAULT NOW(),
    metadata        JSONB DEFAULT '{}'::jsonb         -- extra extracted fields
);

CREATE INDEX idx_papers_domain ON papers(domain);
CREATE INDEX idx_papers_year ON papers(year);
CREATE INDEX idx_papers_status ON papers(processing_status);
CREATE INDEX idx_papers_upload_at ON papers(upload_at DESC);
CREATE INDEX idx_papers_title_trgm ON papers USING gin(title gin_trgm_ops);
CREATE INDEX idx_papers_abstract_trgm ON papers USING gin(abstract gin_trgm_ops);

-- ─── Entities ───────────────────────────────────────────────────
CREATE TABLE entities (
    id              UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    paper_id        UUID NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
    entity_type     entity_type NOT NULL,
    entity_name     TEXT NOT NULL,
    normalized_name TEXT,                             -- lowercased, cleaned
    context         TEXT,                             -- surrounding sentence
    confidence      FLOAT DEFAULT 1.0,
    char_start      INTEGER,
    char_end        INTEGER,
    neo4j_node_id   TEXT,
    created_at      TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX idx_entities_paper_id ON entities(paper_id);
CREATE INDEX idx_entities_type ON entities(entity_type);
CREATE INDEX idx_entities_name ON entities(entity_name);
CREATE INDEX idx_entities_normalized ON entities(normalized_name);

-- ─── Relations ──────────────────────────────────────────────────
CREATE TABLE relations (
    id              UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    paper_id        UUID NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
    head_entity_id  UUID NOT NULL REFERENCES entities(id) ON DELETE CASCADE,
    tail_entity_id  UUID NOT NULL REFERENCES entities(id) ON DELETE CASCADE,
    relation_type   relation_type NOT NULL,
    confidence      FLOAT DEFAULT 1.0,
    context         TEXT,
    neo4j_rel_id    TEXT,
    created_at      TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX idx_relations_paper_id ON relations(paper_id);
CREATE INDEX idx_relations_head ON relations(head_entity_id);
CREATE INDEX idx_relations_tail ON relations(tail_entity_id);
CREATE INDEX idx_relations_type ON relations(relation_type);

-- ─── Research Gaps ──────────────────────────────────────────────
CREATE TABLE research_gaps (
    id                  UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    domain              TEXT NOT NULL,
    gap_title           TEXT NOT NULL,
    gap_description     TEXT NOT NULL,
    confidence_score    FLOAT NOT NULL DEFAULT 0.0,  -- 0-1
    innovation_potential FLOAT DEFAULT 0.0,
    supporting_evidence JSONB DEFAULT '[]'::jsonb,   -- [{paper_id, title, excerpt}]
    related_nodes       JSONB DEFAULT '[]'::jsonb,   -- Neo4j node IDs
    status              gap_status DEFAULT 'detected',
    detected_at         TIMESTAMPTZ DEFAULT NOW(),
    updated_at          TIMESTAMPTZ DEFAULT NOW(),
    session_id          UUID                          -- which agent session
);

CREATE INDEX idx_gaps_domain ON research_gaps(domain);
CREATE INDEX idx_gaps_confidence ON research_gaps(confidence_score DESC);
CREATE INDEX idx_gaps_status ON research_gaps(status);
CREATE INDEX idx_gaps_detected_at ON research_gaps(detected_at DESC);

-- ─── Novelty Evaluations ────────────────────────────────────────
CREATE TABLE novelty_evaluations (
    id                  UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    idea_text           TEXT NOT NULL,
    novelty_score       FLOAT NOT NULL,              -- 0-1
    innovation_potential FLOAT NOT NULL,             -- 0-1
    domain_coverage     FLOAT DEFAULT 0.0,
    methodological_gap  FLOAT DEFAULT 0.0,
    similar_works       JSONB DEFAULT '[]'::jsonb,   -- [{title, similarity, year, domain}]
    feature_vector      JSONB DEFAULT '{}'::jsonb,   -- raw XGBoost features
    evaluated_at        TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX idx_novelty_score ON novelty_evaluations(novelty_score DESC);
CREATE INDEX idx_novelty_eval_at ON novelty_evaluations(evaluated_at DESC);

-- ─── Hypotheses ─────────────────────────────────────────────────
CREATE TABLE hypotheses (
    id                  UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    domain              TEXT,
    gap_id              UUID REFERENCES research_gaps(id),
    hypothesis_text     TEXT NOT NULL,
    rationale           TEXT,
    testability_score   FLOAT DEFAULT 0.0,
    evidence            JSONB DEFAULT '[]'::jsonb,   -- supporting paper refs
    suggested_experiments JSONB DEFAULT '[]'::jsonb,
    session_id          UUID,
    created_at          TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX idx_hypotheses_domain ON hypotheses(domain);
CREATE INDEX idx_hypotheses_gap_id ON hypotheses(gap_id);
CREATE INDEX idx_hypotheses_created_at ON hypotheses(created_at DESC);

-- ─── Proposals ──────────────────────────────────────────────────
CREATE TABLE proposals (
    id              UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    title           TEXT NOT NULL,
    domain          TEXT,
    abstract        TEXT,
    objectives      JSONB DEFAULT '[]'::jsonb,       -- [string]
    methodology     TEXT,
    expected_results TEXT,
    future_scope    TEXT,
    related_gaps    UUID[] DEFAULT '{}',
    novelty_score   FLOAT,
    session_id      UUID,
    export_path     TEXT,
    created_at      TIMESTAMPTZ DEFAULT NOW(),
    updated_at      TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX idx_proposals_domain ON proposals(domain);
CREATE INDEX idx_proposals_created_at ON proposals(created_at DESC);

-- ─── Reviews ────────────────────────────────────────────────────
CREATE TABLE reviews (
    id                          UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    input_text                  TEXT NOT NULL,
    input_type                  TEXT DEFAULT 'idea',  -- 'idea' | 'proposal'
    publication_readiness_score FLOAT NOT NULL,       -- 0-100
    strengths                   JSONB DEFAULT '[]'::jsonb,
    weaknesses                  JSONB DEFAULT '[]'::jsonb,
    missing_experiments         JSONB DEFAULT '[]'::jsonb,
    detailed_feedback           TEXT,
    overall_verdict             TEXT,
    session_id                  UUID,
    created_at                  TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX idx_reviews_created_at ON reviews(created_at DESC);

-- ─── Agent Sessions ─────────────────────────────────────────────
CREATE TABLE agent_sessions (
    id              UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    agent_type      agent_type NOT NULL,
    status          agent_status DEFAULT 'pending',
    input_data      JSONB DEFAULT '{}'::jsonb,
    output_data     JSONB DEFAULT '{}'::jsonb,
    logs            JSONB DEFAULT '[]'::jsonb,        -- [{timestamp, message, progress}]
    error_message   TEXT,
    started_at      TIMESTAMPTZ DEFAULT NOW(),
    completed_at    TIMESTAMPTZ,
    duration_seconds FLOAT
);

CREATE INDEX idx_sessions_agent_type ON agent_sessions(agent_type);
CREATE INDEX idx_sessions_status ON agent_sessions(status);
CREATE INDEX idx_sessions_started_at ON agent_sessions(started_at DESC);

-- ─── Citation Analytics ─────────────────────────────────────────
CREATE TABLE citation_analytics (
    id              UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    paper_id        UUID REFERENCES papers(id) ON DELETE CASCADE,
    domain          TEXT,
    year            INTEGER,
    citation_count  INTEGER DEFAULT 0,
    updated_at      TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX idx_citations_domain_year ON citation_analytics(domain, year);
CREATE INDEX idx_citations_paper_id ON citation_analytics(paper_id);

-- ─── Triggers for updated_at ────────────────────────────────────
CREATE OR REPLACE FUNCTION update_updated_at_column()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = NOW();
    RETURN NEW;
END;
$$ language 'plpgsql';

CREATE TRIGGER update_papers_updated_at
    BEFORE UPDATE ON papers
    FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();

CREATE TRIGGER update_gaps_updated_at
    BEFORE UPDATE ON research_gaps
    FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();

CREATE TRIGGER update_proposals_updated_at
    BEFORE UPDATE ON proposals
    FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();

-- ─── Seed Data (sample domains for demo) ────────────────────────
INSERT INTO citation_analytics (domain, year, citation_count)
VALUES
    ('Natural Language Processing', 2020, 1240),
    ('Natural Language Processing', 2021, 1890),
    ('Natural Language Processing', 2022, 2670),
    ('Natural Language Processing', 2023, 3450),
    ('Natural Language Processing', 2024, 4120),
    ('Computer Vision', 2020, 980),
    ('Computer Vision', 2021, 1340),
    ('Computer Vision', 2022, 1780),
    ('Computer Vision', 2023, 2340),
    ('Computer Vision', 2024, 2980),
    ('Graph Neural Networks', 2020, 560),
    ('Graph Neural Networks', 2021, 890),
    ('Graph Neural Networks', 2022, 1230),
    ('Graph Neural Networks', 2023, 1670),
    ('Graph Neural Networks', 2024, 2010),
    ('Reinforcement Learning', 2020, 720),
    ('Reinforcement Learning', 2021, 1100),
    ('Reinforcement Learning', 2022, 1450),
    ('Reinforcement Learning', 2023, 1890),
    ('Reinforcement Learning', 2024, 2340)
ON CONFLICT DO NOTHING;
