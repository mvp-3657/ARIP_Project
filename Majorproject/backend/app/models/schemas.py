from pydantic import BaseModel, Field, ConfigDict
from typing import Any, Optional
from datetime import datetime
from uuid import UUID
from enum import Enum


# ─── Enums ──────────────────────────────────────────────────────
class PaperStatusEnum(str, Enum):
    uploaded = "uploaded"
    extracting = "extracting"
    building_kg = "building_kg"
    indexing = "indexing"
    completed = "completed"
    failed = "failed"


class EntityTypeEnum(str, Enum):
    METHOD = "METHOD"
    DATASET = "DATASET"
    METRIC = "METRIC"
    RESULT = "RESULT"
    DOMAIN = "DOMAIN"
    LIMITATION = "LIMITATION"
    CONCEPT = "CONCEPT"


class RelationTypeEnum(str, Enum):
    USES_METHOD = "USES_METHOD"
    EVALUATES_ON = "EVALUATES_ON"
    ACHIEVES_RESULT = "ACHIEVES_RESULT"
    HAS_LIMITATION = "HAS_LIMITATION"
    EXTENDS = "EXTENDS"
    OUTPERFORMS = "OUTPERFORMS"
    APPLIED_TO = "APPLIED_TO"
    RELATED_TO = "RELATED_TO"
    CITES = "CITES"


class AgentTypeEnum(str, Enum):
    literature_miner = "literature_miner"
    kg_builder = "kg_builder"
    gap_finder = "gap_finder"
    hypothesis_generator = "hypothesis_generator"
    reviewer = "reviewer"
    proposal_generator = "proposal_generator"


class AgentStatusEnum(str, Enum):
    pending = "pending"
    running = "running"
    completed = "completed"
    failed = "failed"
    cancelled = "cancelled"


# ─── Paper Schemas ───────────────────────────────────────────────
class PaperBase(BaseModel):
    title: Optional[str] = None
    authors: list[dict] = []
    abstract: Optional[str] = None
    year: Optional[int] = None
    domain: Optional[str] = None
    keywords: list[str] = []


class PaperCreate(PaperBase):
    pdf_path: str
    title:    Optional[str] = None
    abstract: Optional[str] = None
    year:     Optional[int] = None
    domain:   Optional[str] = None
    authors:  list[dict]    = []
    keywords: list[str]     = []


class PaperResponse(PaperBase):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    pdf_path: str
    page_count: Optional[int] = None
    processing_status: PaperStatusEnum
    error_message: Optional[str] = None
    neo4j_node_id: Optional[str] = None
    upload_at: Optional[datetime] = None


class PaperListResponse(BaseModel):
    papers: list[PaperResponse]
    total: int
    page: int
    page_size: int


# ─── Entity Schemas ──────────────────────────────────────────────
class EntityBase(BaseModel):
    entity_type: EntityTypeEnum
    entity_name: str
    normalized_name: Optional[str] = None
    context: Optional[str] = None
    confidence: float = 1.0


class EntityCreate(EntityBase):
    paper_id: UUID


class EntityResponse(EntityBase):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    paper_id: UUID
    created_at: Optional[datetime] = None


# ─── Relation Schemas ────────────────────────────────────────────
class RelationBase(BaseModel):
    relation_type: RelationTypeEnum
    confidence: float = 1.0
    context: Optional[str] = None


class RelationCreate(RelationBase):
    paper_id: UUID
    head_entity_id: UUID
    tail_entity_id: UUID


class RelationResponse(RelationBase):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    paper_id: UUID
    head_entity_id: UUID
    tail_entity_id: UUID


# ─── Knowledge Graph Schemas ─────────────────────────────────────
class KGNode(BaseModel):
    id: Any
    label: str
    name: str
    type: Optional[str] = None
    description: Optional[str] = None
    size: Optional[float] = 10.0
    color: Optional[str] = None


class KGEdge(BaseModel):
    id: Any
    source: Any
    target: Any
    label: str


class KGGraphResponse(BaseModel):
    nodes: list[KGNode]
    edges: list[KGEdge]
    stats: Optional[dict] = None


# ─── Gap Schemas ─────────────────────────────────────────────────
class GapDetectionRequest(BaseModel):
    domain: str
    limit: int = Field(default=20, ge=1, le=100)


class ResearchGap(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: Optional[UUID] = None
    domain: str
    gap_title: str
    gap_description: str
    confidence_score: float
    innovation_potential: float = 0.0
    supporting_evidence: list[dict] = []
    status: Optional[str] = "detected"
    detected_at: Optional[datetime] = None


class GapDetectionResponse(BaseModel):
    domain: str
    gaps: list[ResearchGap]
    total_found: int
    session_id: Optional[str] = None


# ─── Novelty Schemas ─────────────────────────────────────────────
class NoveltyRequest(BaseModel):
    idea_text: str = Field(..., min_length=20)
    domain: Optional[str] = None


class SimilarWork(BaseModel):
    title: str
    similarity: float
    year: Optional[int] = None
    domain: Optional[str] = None
    abstract_snippet: Optional[str] = None


class NoveltyScore(BaseModel):
    novelty_score: float = Field(..., ge=0.0, le=1.0)
    innovation_potential: float = Field(..., ge=0.0, le=1.0)
    domain_coverage: float = 0.0
    methodological_gap: float = 0.0
    evidence_strength: float = 0.0
    similar_works: list[SimilarWork] = []
    key_insights: list[str] = []


class NoveltyResponse(BaseModel):
    id: Optional[UUID] = None
    idea_text: str
    scores: NoveltyScore
    evaluated_at: Optional[datetime] = None


# ─── RAG Schemas ─────────────────────────────────────────────────
class RAGRequest(BaseModel):
    query: str
    n_results: int = Field(default=10, ge=1, le=50)
    domain: Optional[str] = None
    include_contradictions: bool = True


class RAGResult(BaseModel):
    id: str
    text: str
    metadata: dict
    score: float
    source: str
    is_contradiction: bool = False


class RAGResponse(BaseModel):
    query: str
    supporting: list[RAGResult]
    contradicting: list[RAGResult]
    total_retrieved: int


class RAGGenerateRequest(BaseModel):
    prompt: str
    query: Optional[str] = None
    n_context: int = Field(default=5, ge=1, le=20)
    provider: Optional[str] = None


# ─── Agent Schemas ───────────────────────────────────────────────
class AgentRunRequest(BaseModel):
    agent_type: AgentTypeEnum
    input_data: dict = {}


class AgentLog(BaseModel):
    timestamp: datetime
    message: str
    progress: float = 0.0
    level: str = "info"


class AgentSessionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    agent_type: AgentTypeEnum
    status: AgentStatusEnum
    input_data: dict = {}
    output_data: dict = {}
    logs: list[dict] = []
    error_message: Optional[str] = None
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    duration_seconds: Optional[float] = None


# ─── Hypothesis Schemas ──────────────────────────────────────────
class HypothesisRequest(BaseModel):
    domain: str
    gap_description: Optional[str] = None
    gap_id: Optional[UUID] = None
    num_hypotheses: int = Field(default=3, ge=1, le=10)


class HypothesisItem(BaseModel):
    hypothesis_text: str
    rationale: str
    testability_score: float = 0.0
    evidence: list[dict] = []
    suggested_experiments: list[str] = []


class HypothesisResponse(BaseModel):
    id: Optional[UUID] = None
    domain: str
    hypotheses: list[HypothesisItem]
    session_id: Optional[str] = None
    created_at: Optional[datetime] = None


# ─── Proposal Schemas ────────────────────────────────────────────
class ProposalRequest(BaseModel):
    topic: str
    domain: str
    gap_ids: list[UUID] = []
    additional_context: Optional[str] = None


class ProposalSection(BaseModel):
    title: str
    content: str


class ProposalResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: Optional[UUID] = None
    title: str
    domain: Optional[str] = None
    abstract: Optional[str] = None
    objectives: list[str] = []
    methodology: Optional[str] = None
    expected_results: Optional[str] = None
    future_scope: Optional[str] = None
    novelty_score: Optional[float] = None
    session_id: Optional[str] = None
    created_at: Optional[datetime] = None


# ─── Review Schemas ──────────────────────────────────────────────
class ReviewRequest(BaseModel):
    text: str = Field(..., min_length=50)
    input_type: str = Field(default="idea", pattern="^(idea|proposal)$")


class ReviewResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: Optional[UUID] = None
    publication_readiness_score: float
    strengths: list[str]
    weaknesses: list[str]
    missing_experiments: list[str]
    detailed_feedback: Optional[str] = None
    overall_verdict: Optional[str] = None
    session_id: Optional[str] = None
    created_at: Optional[datetime] = None


# ─── Trends Schemas ──────────────────────────────────────────────
class TopicTrend(BaseModel):
    topic: str
    year: int
    count: int
    growth_rate: Optional[float] = None


class CitationTrend(BaseModel):
    domain: str
    year: int
    citation_count: int


class OverviewStats(BaseModel):
    total_papers: int
    total_domains: int
    total_entities: int
    total_gaps: int
    total_hypotheses: int
    total_proposals: int
    kg_nodes: int
    kg_edges: int
    chroma_docs: int


class TrendsResponse(BaseModel):
    topic_trends: list[TopicTrend]
    citation_trends: list[CitationTrend]
    emerging_topics: list[dict]
    domain_distribution: dict
