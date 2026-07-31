from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession
from app.core.database import get_db
from app.core.neo4j_client import neo4j_client
from app.core.chroma_client import chroma_client
from app.models.schemas import RAGRequest, RAGResponse, RAGGenerateRequest
from app.services.rag_service import rag_service

router = APIRouter(prefix="/rag", tags=["RAG"])


@router.post("/retrieve", response_model=RAGResponse)
async def retrieve(request: RAGRequest):
    return await rag_service.hybrid_retrieve(
        query=request.query,
        chroma_client=chroma_client,
        neo4j_client=neo4j_client,
        n_results=request.n_results,
        domain=request.domain,
    )


@router.post("/generate")
async def generate(request: RAGGenerateRequest):
    rag_response = await rag_service.hybrid_retrieve(
        query=request.query or request.prompt,
        chroma_client=chroma_client,
        neo4j_client=neo4j_client,
        n_results=request.n_context,
    )
    text = await rag_service.generate_with_context(
        prompt=request.prompt,
        rag_response=rag_response,
        provider=request.provider,
    )
    return {
        "generated_text": text,
        "sources_used": len(rag_response.supporting),
        "contradictions_detected": len(rag_response.contradicting),
    }
