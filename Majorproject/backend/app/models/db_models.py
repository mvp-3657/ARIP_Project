from sqlalchemy import (
    Column, String, Text, Integer, Float, Boolean,
    DateTime, ForeignKey, Enum as SAEnum, ARRAY, JSON
)
from sqlalchemy.dialects.postgresql import UUID as PGUUID
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
from app.core.database import Base
import uuid
import enum


# ─── Enums ──────────────────────────────────────────────────────
class PaperStatus(str, enum.Enum):
    uploaded = "uploaded"
    extracting = "extracting"
    building_kg = "building_kg"
    indexing = "indexing"
    completed = "completed"
    failed = "failed"


class EntityTypeEnum(str, enum.Enum):
    METHOD = "METHOD"
    DATASET = "DATASET"
    METRIC = "METRIC"
    RESULT = "RESULT"
    DOMAIN = "DOMAIN"
    LIMITATION = "LIMITATION"
    CONCEPT = "CONCEPT"


class RelationTypeEnum(str, enum.Enum):
    USES_METHOD = "USES_METHOD"
    EVALUATES_ON = "EVALUATES_ON"
    ACHIEVES_RESULT = "ACHIEVES_RESULT"
    HAS_LIMITATION = "HAS_LIMITATION"
    EXTENDS = "EXTENDS"
    OUTPERFORMS = "OUTPERFORMS"
    APPLIED_TO = "APPLIED_TO"
    RELATED_TO = "RELATED_TO"
    CITES = "CITES"


class AgentTypeEnum(str, enum.Enum):
    literature_miner = "literature_miner"
    kg_builder = "kg_builder"
    gap_finder = "gap_finder"
    hypothesis_generator = "hypothesis_generator"
    reviewer = "reviewer"
    proposal_generator = "proposal_generator"


class AgentStatusEnum(str, enum.Enum):
    pending = "pending"
    running = "running"
    completed = "completed"
    failed = "failed"
    cancelled = "cancelled"


class GapStatusEnum(str, enum.Enum):
    detected = "detected"
    investigating = "investigating"
    confirmed = "confirmed"
    addressed = "addressed"
    invalid = "invalid"


# ─── Paper ──────────────────────────────────────────────────────
class Paper(Base):
    __tablename__ = "papers"

    id = Column(PGUUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    title = Column(Text)
    authors = Column(JSON, default=list)
    abstract = Column(Text)
    year = Column(Integer)
    domain = Column(String(200))
    keywords = Column(JSON, default=list)   # JSON works on both SQLite and PostgreSQL
    pdf_path = Column(Text, nullable=False)
    pdf_hash = Column(String(64))
    page_count = Column(Integer)
    processing_status = Column(
        SAEnum(PaperStatus), default=PaperStatus.uploaded
    )
    error_message = Column(Text)
    neo4j_node_id = Column(String(100))
    upload_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())
    metadata_ = Column("metadata", JSON, default=dict)

    entities = relationship("Entity", back_populates="paper", cascade="all, delete")
    relations = relationship("Relation", back_populates="paper", cascade="all, delete")


# ─── Entity ─────────────────────────────────────────────────────
class Entity(Base):
    __tablename__ = "entities"

    id = Column(PGUUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    paper_id = Column(PGUUID(as_uuid=True), ForeignKey("papers.id", ondelete="CASCADE"), nullable=False)
    entity_type = Column(SAEnum(EntityTypeEnum), nullable=False)
    entity_name = Column(Text, nullable=False)
    normalized_name = Column(Text)
    context = Column(Text)
    confidence = Column(Float, default=1.0)
    char_start = Column(Integer)
    char_end = Column(Integer)
    neo4j_node_id = Column(String(100))
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    paper = relationship("Paper", back_populates="entities")


# ─── Relation ───────────────────────────────────────────────────
class Relation(Base):
    __tablename__ = "relations"

    id = Column(PGUUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    paper_id = Column(PGUUID(as_uuid=True), ForeignKey("papers.id", ondelete="CASCADE"), nullable=False)
    head_entity_id = Column(PGUUID(as_uuid=True), ForeignKey("entities.id", ondelete="CASCADE"), nullable=False)
    tail_entity_id = Column(PGUUID(as_uuid=True), ForeignKey("entities.id", ondelete="CASCADE"), nullable=False)
    relation_type = Column(SAEnum(RelationTypeEnum), nullable=False)
    confidence = Column(Float, default=1.0)
    context = Column(Text)
    neo4j_rel_id = Column(String(100))
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    paper = relationship("Paper", back_populates="relations")


# ─── Research Gap ────────────────────────────────────────────────
class ResearchGap(Base):
    __tablename__ = "research_gaps"

    id = Column(PGUUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    domain = Column(Text, nullable=False)
    gap_title = Column(Text, nullable=False)
    gap_description = Column(Text, nullable=False)
    confidence_score = Column(Float, nullable=False, default=0.0)
    innovation_potential = Column(Float, default=0.0)
    supporting_evidence = Column(JSON, default=list)
    related_nodes = Column(JSON, default=list)
    status = Column(SAEnum(GapStatusEnum), default=GapStatusEnum.detected)
    detected_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), server_default=func.now())
    session_id = Column(PGUUID(as_uuid=True))


# ─── Novelty Evaluation ──────────────────────────────────────────
class NoveltyEvaluation(Base):
    __tablename__ = "novelty_evaluations"

    id = Column(PGUUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    idea_text = Column(Text, nullable=False)
    novelty_score = Column(Float, nullable=False)
    innovation_potential = Column(Float, nullable=False)
    domain_coverage = Column(Float, default=0.0)
    methodological_gap = Column(Float, default=0.0)
    similar_works = Column(JSON, default=list)
    feature_vector = Column(JSON, default=dict)
    evaluated_at = Column(DateTime(timezone=True), server_default=func.now())


# ─── Hypothesis ──────────────────────────────────────────────────
class Hypothesis(Base):
    __tablename__ = "hypotheses"

    id = Column(PGUUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    domain = Column(Text)
    gap_id = Column(PGUUID(as_uuid=True), ForeignKey("research_gaps.id"), nullable=True)
    hypothesis_text = Column(Text, nullable=False)
    rationale = Column(Text)
    testability_score = Column(Float, default=0.0)
    evidence = Column(JSON, default=list)
    suggested_experiments = Column(JSON, default=list)
    session_id = Column(PGUUID(as_uuid=True))
    created_at = Column(DateTime(timezone=True), server_default=func.now())


# ─── Proposal ────────────────────────────────────────────────────
class Proposal(Base):
    __tablename__ = "proposals"

    id = Column(PGUUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    title = Column(Text, nullable=False)
    domain = Column(Text)
    abstract = Column(Text)
    objectives = Column(JSON, default=list)
    methodology = Column(Text)
    expected_results = Column(Text)
    future_scope = Column(Text)
    novelty_score = Column(Float)
    session_id = Column(PGUUID(as_uuid=True))
    export_path = Column(Text)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), server_default=func.now())


# ─── Review ──────────────────────────────────────────────────────
class Review(Base):
    __tablename__ = "reviews"

    id = Column(PGUUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    input_text = Column(Text, nullable=False)
    input_type = Column(String(20), default="idea")
    publication_readiness_score = Column(Float, nullable=False)
    strengths = Column(JSON, default=list)
    weaknesses = Column(JSON, default=list)
    missing_experiments = Column(JSON, default=list)
    detailed_feedback = Column(Text)
    overall_verdict = Column(Text)
    session_id = Column(PGUUID(as_uuid=True))
    created_at = Column(DateTime(timezone=True), server_default=func.now())


# ─── Agent Session ───────────────────────────────────────────────
class AgentSession(Base):
    __tablename__ = "agent_sessions"

    id = Column(PGUUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    agent_type = Column(SAEnum(AgentTypeEnum), nullable=False)
    status = Column(SAEnum(AgentStatusEnum), default=AgentStatusEnum.pending)
    input_data = Column(JSON, default=dict)
    output_data = Column(JSON, default=dict)
    logs = Column(JSON, default=list)
    error_message = Column(Text)
    started_at = Column(DateTime(timezone=True), server_default=func.now())
    completed_at = Column(DateTime(timezone=True))
    duration_seconds = Column(Float)


# ─── Citation Analytics ──────────────────────────────────────────
class CitationAnalytic(Base):
    __tablename__ = "citation_analytics"

    id = Column(PGUUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    paper_id = Column(PGUUID(as_uuid=True), ForeignKey("papers.id", ondelete="CASCADE"), nullable=True)
    domain = Column(Text)
    year = Column(Integer)
    citation_count = Column(Integer, default=0)
    updated_at = Column(DateTime(timezone=True), server_default=func.now())
