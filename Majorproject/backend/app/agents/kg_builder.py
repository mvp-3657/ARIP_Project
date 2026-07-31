"""Agent 2: KG Builder — populates Neo4j from extracted entities and relations."""
import asyncio
from loguru import logger
from app.services.kg_service import kg_service
from app.core.database import AsyncSessionLocal
from app.models.db_models import Paper, PaperStatus
from sqlalchemy import select
import uuid


class KGBuilderAgent:
    def __init__(self, orchestrator):
        self.orchestrator = orchestrator

    async def run(self, input_data: dict, session_id: str) -> dict:
        paper_id = input_data.get("paper_id")
        entities = input_data.get("entities", [])
        relations = input_data.get("relations", [])
        paper_meta = input_data.get("metadata", {})

        if not paper_id:
            raise ValueError("paper_id required")

        o = self.orchestrator
        sid = session_id

        # Fetch paper metadata from DB if not provided
        if not paper_meta:
            async with AsyncSessionLocal() as db:
                result = await db.execute(select(Paper).where(Paper.id == uuid.UUID(paper_id)))
                paper = result.scalar_one_or_none()
                if paper:
                    paper_meta = {
                        "title": paper.title,
                        "year": paper.year,
                        "domain": paper.domain,
                        "abstract": paper.abstract,
                        "authors": paper.authors or [],
                    }

        await o.stream_progress(sid, "🔨 Creating Paper node in Neo4j...", 0.15)
        neo4j_id = await kg_service.build_from_paper(
            paper_id=paper_id,
            paper_meta=paper_meta,
            entities=entities,
            relations=relations,
            neo4j_client=o.neo4j,
        )

        await o.stream_progress(sid, f"🔗 Created {len(entities)} entity nodes...", 0.55)
        await asyncio.sleep(0.1)

        await o.stream_progress(sid, f"🕸️  Linked {len(relations)} relationships...", 0.80)

        # Update paper with neo4j_node_id
        async with AsyncSessionLocal() as db:
            await paper_service_update(db, paper_id, neo4j_id)

        # Collect graph stats
        stats = await o.neo4j.get_graph_stats()
        await o.stream_progress(sid, "✅ Knowledge Graph built successfully!", 1.0)

        return {
            "paper_id": paper_id,
            "neo4j_node_id": neo4j_id,
            "entities_added": len(entities),
            "relations_added": len(relations),
            "graph_stats": stats,
        }


async def paper_service_update(db, paper_id: str, neo4j_id: str):
    from app.models.db_models import Paper
    from sqlalchemy import select
    result = await db.execute(select(Paper).where(Paper.id == uuid.UUID(paper_id)))
    paper = result.scalar_one_or_none()
    if paper:
        paper.neo4j_node_id = neo4j_id
        paper.processing_status = PaperStatus.building_kg
        await db.commit()
