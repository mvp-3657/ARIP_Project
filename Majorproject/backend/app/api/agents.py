import uuid
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.ext.asyncio import AsyncSession
from app.core.database import get_db
from app.core.neo4j_client import neo4j_client
from app.core.chroma_client import chroma_client
from app.core.redis_client import redis_client
from app.models.schemas import AgentRunRequest, AgentSessionResponse
from app.agents.orchestrator import AgentOrchestrator

router = APIRouter(prefix="/agents", tags=["Agents"])


def get_orchestrator():
    return AgentOrchestrator(redis_client, neo4j_client, chroma_client)


@router.post("/run")
async def run_agent(
    request: AgentRunRequest,
    db: AsyncSession = Depends(get_db),
    orch: AgentOrchestrator = Depends(get_orchestrator),
):
    return await orch.run_agent(db, request.agent_type.value, request.input_data)


@router.get("/sessions")
async def list_sessions(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    db: AsyncSession = Depends(get_db),
    orch: AgentOrchestrator = Depends(get_orchestrator),
):
    sessions = await orch.list_sessions(db, (page - 1) * page_size, page_size)
    return {
        "sessions": [AgentSessionResponse.model_validate(s) for s in sessions],
        "page": page, "page_size": page_size,
    }


@router.get("/sessions/{session_id}", response_model=AgentSessionResponse)
async def get_session(
    session_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
    orch: AgentOrchestrator = Depends(get_orchestrator),
):
    session = await orch.get_session(db, session_id)
    if not session:
        raise HTTPException(404, "Session not found")
    return AgentSessionResponse.model_validate(session)
