from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession
from app.core.database import get_db
from app.core.neo4j_client import neo4j_client
from app.core.chroma_client import chroma_client
from app.services.analytics_service import analytics_service

router = APIRouter(prefix="/trends", tags=["Trends"])


@router.get("/overview")
async def get_overview(db: AsyncSession = Depends(get_db)):
    return await analytics_service.get_overview_stats(db, neo4j_client, chroma_client)


@router.get("/topics")
async def get_topic_trends(db: AsyncSession = Depends(get_db)):
    trends = await analytics_service.get_topic_trends(db)
    return {"trends": trends}


@router.get("/citations")
async def get_citation_trends(db: AsyncSession = Depends(get_db)):
    trends = await analytics_service.get_citation_trends(db)
    return {"trends": trends}


@router.get("/domains")
async def get_domain_distribution(db: AsyncSession = Depends(get_db)):
    dist = await analytics_service.get_domain_distribution(db)
    return {"distribution": dist}


@router.get("/emerging")
async def get_emerging_topics(db: AsyncSession = Depends(get_db)):
    topics = await analytics_service.get_emerging_topics(db)
    return {"emerging_topics": topics}
