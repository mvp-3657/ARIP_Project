import uuid
from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from app.core.database import get_db
from app.core.neo4j_client import neo4j_client
from app.core.chroma_client import chroma_client
from app.core.redis_client import redis_client
from app.models.schemas import HypothesisRequest, HypothesisResponse, HypothesisItem
from app.models.db_models import Hypothesis
from app.agents.orchestrator import AgentOrchestrator

router = APIRouter(prefix="/hypothesis", tags=["Hypothesis"])


@router.post("/generate")
async def generate_hypothesis(request: HypothesisRequest, db: AsyncSession = Depends(get_db)):
    orch = AgentOrchestrator(redis_client, neo4j_client, chroma_client)
    return await orch.run_agent(db, "hypothesis_generator", {
        "domain": request.domain,
        "gap_description": request.gap_description or "",
        "gap_id": str(request.gap_id) if request.gap_id else None,
        "num_hypotheses": request.num_hypotheses,
    })


@router.get("/")
async def list_hypotheses(
    domain: str | None = None,
    page: int = Query(1, ge=1),
    page_size: int = Query(10, ge=1, le=50),
    db: AsyncSession = Depends(get_db),
):
    q = select(Hypothesis).order_by(Hypothesis.created_at.desc())
    if domain:
        q = q.where(Hypothesis.domain == domain)
    q = q.offset((page - 1) * page_size).limit(page_size)
    result = await db.execute(q)
    hypotheses = result.scalars().all()
    return {
        "hypotheses": [
            {
                "id": str(h.id),
                "domain": h.domain,
                "hypothesis_text": h.hypothesis_text,
                "rationale": h.rationale,
                "testability_score": h.testability_score,
                "suggested_experiments": h.suggested_experiments or [],
                "created_at": h.created_at.isoformat() if h.created_at else None,
            }
            for h in hypotheses
        ],
        "page": page, "page_size": page_size,
    }
