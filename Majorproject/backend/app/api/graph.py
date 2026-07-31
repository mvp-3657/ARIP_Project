import uuid
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func
from app.core.database import get_db
from app.core.neo4j_client import neo4j_client
from app.core.chroma_client import chroma_client
from app.models.schemas import KGGraphResponse, KGNode, KGEdge
from app.services.kg_service import kg_service

router = APIRouter(prefix="/graph", tags=["Knowledge Graph"])


@router.get("/data", response_model=KGGraphResponse)
async def get_graph_data(domain: str | None = Query(None)):
    data = await kg_service.get_visualization_data(neo4j_client, domain)
    stats = await kg_service.get_stats(neo4j_client)
    return KGGraphResponse(
        nodes=[KGNode(**n) for n in data["nodes"]],
        edges=[KGEdge(**e) for e in data["edges"]],
        stats=stats,
    )


@router.get("/stats")
async def get_graph_stats():
    return await neo4j_client.get_graph_stats()


@router.get("/search")
async def search_graph(q: str = Query(..., min_length=2), limit: int = Query(20, ge=1, le=50)):
    results = await neo4j_client.search_nodes(q, limit=limit)
    return {"query": q, "results": results, "total": len(results)}


@router.get("/node/{node_id}")
async def get_node(node_id: int, depth: int = Query(2, ge=1, le=3)):
    neighbors = await neo4j_client.get_node_neighbors(node_id, depth)
    return {"node_id": node_id, "neighbors": neighbors}
