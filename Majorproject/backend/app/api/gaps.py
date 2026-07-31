import uuid
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func
from app.core.database import get_db
from app.core.neo4j_client import neo4j_client
from app.core.chroma_client import chroma_client
from app.core.redis_client import redis_client
from app.models.schemas import GapDetectionRequest, GapDetectionResponse, ResearchGap
from app.models.db_models import ResearchGap as ResearchGapModel, GapStatusEnum
from app.agents.orchestrator import AgentOrchestrator

router = APIRouter(prefix="/gaps", tags=["Research Gaps"])


@router.post("/detect", response_model=dict)
async def detect_gaps(request: GapDetectionRequest, db: AsyncSession = Depends(get_db)):
    orch = AgentOrchestrator(redis_client, neo4j_client, chroma_client)
    result = await orch.run_agent(db, "gap_finder", {
        "domain": request.domain,
        "limit": request.limit,
    })
    return result


@router.get("/", response_model=dict)
async def list_gaps(
    domain: str | None = None,
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    db: AsyncSession = Depends(get_db),
):
    q = select(ResearchGapModel).order_by(ResearchGapModel.confidence_score.desc())
    count_q = select(func.count()).select_from(ResearchGapModel)
    if domain:
        q = q.where(ResearchGapModel.domain == domain)
        count_q = count_q.where(ResearchGapModel.domain == domain)
    q = q.offset((page - 1) * page_size).limit(page_size)
    result = await db.execute(q)
    count = await db.scalar(count_q)
    gaps = result.scalars().all()
    return {
        "gaps": [ResearchGap.model_validate(g) for g in gaps],
        "total": count,
        "page": page,
        "page_size": page_size,
    }


@router.get("/{gap_id}")
async def get_gap(gap_id: uuid.UUID, db: AsyncSession = Depends(get_db)):
    result = await db.execute(
        select(ResearchGapModel).where(ResearchGapModel.id == gap_id)
    )
    gap = result.scalar_one_or_none()
    if not gap:
        raise HTTPException(404, "Gap not found")
    return ResearchGap.model_validate(gap)


@router.put("/{gap_id}/status")
async def update_gap_status(
    gap_id: uuid.UUID,
    status: GapStatusEnum,
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(
        select(ResearchGapModel).where(ResearchGapModel.id == gap_id)
    )
    gap = result.scalar_one_or_none()
    if not gap:
        raise HTTPException(404, "Gap not found")
    gap.status = status
    await db.commit()
    return {"gap_id": str(gap_id), "status": status}
