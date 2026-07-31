import uuid
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from app.core.database import get_db
from app.core.neo4j_client import neo4j_client
from app.core.chroma_client import chroma_client
from app.models.schemas import NoveltyRequest, NoveltyResponse, NoveltyScore
from app.models.db_models import NoveltyEvaluation
from ml.novelty_prediction.inference import novelty_predictor
from datetime import datetime, timezone

router = APIRouter(prefix="/novelty", tags=["Novelty"])


@router.post("/score", response_model=NoveltyResponse)
async def score_novelty(request: NoveltyRequest, db: AsyncSession = Depends(get_db)):
    result = await novelty_predictor.score(
        idea_text=request.idea_text,
        chroma_client=chroma_client,
        neo4j_client=neo4j_client,
        domain=request.domain,
    )
    # Persist to DB
    eval_record = NoveltyEvaluation(
        idea_text=request.idea_text,
        novelty_score=result["scores"]["novelty_score"],
        innovation_potential=result["scores"]["innovation_potential"],
        domain_coverage=result["scores"].get("domain_coverage", 0.0),
        methodological_gap=result["scores"].get("methodological_gap", 0.0),
        similar_works=result["scores"].get("similar_works", []),
        feature_vector=result.get("feature_vector", {}),
    )
    db.add(eval_record)
    await db.commit()
    await db.refresh(eval_record)

    scores = result["scores"]
    return NoveltyResponse(
        id=eval_record.id,
        idea_text=request.idea_text,
        scores=NoveltyScore(
            novelty_score=scores["novelty_score"],
            innovation_potential=scores["innovation_potential"],
            domain_coverage=scores.get("domain_coverage", 0.0),
            methodological_gap=scores.get("methodological_gap", 0.0),
            evidence_strength=scores.get("evidence_strength", 0.5),
            similar_works=scores.get("similar_works", []),
            key_insights=scores.get("key_insights", []),
        ),
        evaluated_at=eval_record.evaluated_at,
    )


@router.get("/history")
async def get_novelty_history(
    page: int = Query(1, ge=1),
    page_size: int = Query(10, ge=1, le=50),
    db: AsyncSession = Depends(get_db),
):
    q = (
        select(NoveltyEvaluation)
        .order_by(NoveltyEvaluation.evaluated_at.desc())
        .offset((page - 1) * page_size)
        .limit(page_size)
    )
    result = await db.execute(q)
    records = result.scalars().all()
    return {
        "history": [
            {
                "id": str(r.id),
                "idea_text": r.idea_text[:150] + "..." if len(r.idea_text) > 150 else r.idea_text,
                "novelty_score": r.novelty_score,
                "innovation_potential": r.innovation_potential,
                "evaluated_at": r.evaluated_at.isoformat() if r.evaluated_at else None,
            }
            for r in records
        ],
        "page": page,
        "page_size": page_size,
    }
