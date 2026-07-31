"""
Agent Orchestrator — routes tasks to specialized agents,
manages sessions, and streams progress via Redis pub/sub.
"""
import uuid
import asyncio
from datetime import datetime, timezone
from loguru import logger
from sqlalchemy.ext.asyncio import AsyncSession
from app.models.db_models import AgentSession, AgentStatusEnum, AgentTypeEnum
from app.core.redis_client import RedisClient
from app.core.neo4j_client import Neo4jClient
from app.core.chroma_client import ChromaClient
from sqlalchemy import select


class AgentOrchestrator:
    def __init__(
        self,
        redis_client: RedisClient,
        neo4j_client: Neo4jClient,
        chroma_client: ChromaClient,
    ):
        self.redis = redis_client
        self.neo4j = neo4j_client
        self.chroma = chroma_client

    async def create_session(
        self, db: AsyncSession, agent_type: str, input_data: dict
    ) -> AgentSession:
        session = AgentSession(
            id=uuid.uuid4(),
            agent_type=agent_type,
            status=AgentStatusEnum.pending,
            input_data=input_data,
            logs=[],
        )
        db.add(session)
        await db.commit()
        await db.refresh(session)
        return session

    async def stream_progress(
        self, session_id: str, message: str, progress: float = 0.0, level: str = "info"
    ):
        payload = {
            "session_id": session_id,
            "message": message,
            "progress": progress,
            "level": level,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        try:
            await self.redis.publish(f"agent:{session_id}", payload)
        except Exception:
            pass  # Redis is optional — pipeline continues without it
        logger.info(f"[{session_id[:8]}] {message} ({progress:.0%})")

    async def update_session(
        self,
        db: AsyncSession,
        session_id: uuid.UUID,
        status: str,
        output_data: dict = {},
        error_message: str | None = None,
        log_entry: dict | None = None,
    ):
        result = await db.execute(
            select(AgentSession).where(AgentSession.id == session_id)
        )
        session = result.scalar_one_or_none()
        if session:
            session.status = status
            if output_data:
                session.output_data = output_data
            if error_message:
                session.error_message = error_message
            if log_entry:
                logs = list(session.logs or [])
                logs.append(log_entry)
                session.logs = logs
            if status in ("completed", "failed"):
                session.completed_at = datetime.now(timezone.utc)
                if session.started_at:
                    delta = datetime.now(timezone.utc) - session.started_at.replace(tzinfo=timezone.utc)
                    session.duration_seconds = delta.total_seconds()
            await db.commit()

    async def run_agent(
        self, db: AsyncSession, agent_type: str, input_data: dict
    ) -> dict:
        """Create session and run agent asynchronously."""
        session = await self.create_session(db, agent_type, input_data)
        session_id = str(session.id)

        # Run in background
        asyncio.create_task(
            self._execute_agent(db, session_id, agent_type, input_data)
        )

        return {
            "session_id": session_id,
            "agent_type": agent_type,
            "status": "pending",
            "message": f"Agent '{agent_type}' started. Stream updates at /ws/{session_id}",
        }

    async def _execute_agent(
        self,
        db: AsyncSession,
        session_id: str,
        agent_type: str,
        input_data: dict,
    ):
        from app.agents.literature_miner import LiteratureMinerAgent
        from app.agents.kg_builder import KGBuilderAgent
        from app.agents.gap_finder import GapFinderAgent
        from app.agents.hypothesis_agent import HypothesisAgent
        from app.agents.reviewer_agent import ReviewerAgent
        from app.agents.proposal_agent import ProposalAgent

        agent_map = {
            "literature_miner": LiteratureMinerAgent,
            "kg_builder": KGBuilderAgent,
            "gap_finder": GapFinderAgent,
            "hypothesis_generator": HypothesisAgent,
            "reviewer": ReviewerAgent,
            "proposal_generator": ProposalAgent,
        }

        AgentClass = agent_map.get(agent_type)
        if not AgentClass:
            await self.update_session(
                db, uuid.UUID(session_id), "failed",
                error_message=f"Unknown agent type: {agent_type}"
            )
            return

        await self.update_session(db, uuid.UUID(session_id), "running")
        try:
            agent = AgentClass(self)
            output = await agent.run(input_data, session_id)
            await self.update_session(
                db, uuid.UUID(session_id), "completed", output_data=output or {}
            )
            await self.stream_progress(session_id, "✅ Agent completed successfully", 1.0, "success")
        except Exception as e:
            logger.error(f"Agent {agent_type} failed: {e}")
            await self.update_session(
                db, uuid.UUID(session_id), "failed", error_message=str(e)
            )
            await self.stream_progress(session_id, f"❌ Agent failed: {str(e)}", 1.0, "error")

    async def get_session(self, db: AsyncSession, session_id: uuid.UUID) -> AgentSession | None:
        result = await db.execute(
            select(AgentSession).where(AgentSession.id == session_id)
        )
        return result.scalar_one_or_none()

    async def list_sessions(
        self, db: AsyncSession, skip: int = 0, limit: int = 20
    ) -> list[AgentSession]:
        result = await db.execute(
            select(AgentSession)
            .order_by(AgentSession.started_at.desc())
            .offset(skip).limit(limit)
        )
        return result.scalars().all()
