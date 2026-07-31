from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession
from app.core.database import get_db
from app.core.neo4j_client import neo4j_client
from app.core.chroma_client import chroma_client
from app.core.redis_client import redis_client
from app.models.schemas import ReviewRequest, ReviewResponse
from app.agents.orchestrator import AgentOrchestrator
from app.models.db_models import Review
from sqlalchemy import select

router = APIRouter(prefix="/review", tags=["Review"])


@router.post("/generate")
async def generate_review(request: ReviewRequest, db: AsyncSession = Depends(get_db)):
    orch = AgentOrchestrator(redis_client, neo4j_client, chroma_client)
    return await orch.run_agent(db, "reviewer", {
        "text": request.text,
        "input_type": request.input_type,
    })


@router.get("/history")
async def get_review_history(db: AsyncSession = Depends(get_db)):
    result = await db.execute(
        select(Review).order_by(Review.created_at.desc()).limit(20)
    )
    reviews = result.scalars().all()
    return {
        "reviews": [
            {
                "id": str(r.id),
                "input_text": r.input_text[:100] + "...",
                "input_type": r.input_type,
                "publication_readiness_score": r.publication_readiness_score,
                "overall_verdict": r.overall_verdict,
                "created_at": r.created_at.isoformat() if r.created_at else None,
            }
            for r in reviews
        ]
    }
