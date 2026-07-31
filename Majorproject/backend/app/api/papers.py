import uuid, os
from fastapi import APIRouter, UploadFile, File, Depends, HTTPException, BackgroundTasks, Query
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from app.core.database import get_db
from app.core.neo4j_client import neo4j_client
from app.core.chroma_client import chroma_client
from app.models.schemas import PaperResponse, PaperListResponse, PaperCreate
from app.models.db_models import PaperStatus, Entity, Relation
from app.services.paper_service import paper_service
from app.core.config import settings
from loguru import logger

router = APIRouter(prefix="/papers", tags=["Papers"])


async def _process_paper_pipeline(paper_id: str, pdf_path: str):
    """Background task: mine → build KG → index."""
    from app.core.database import AsyncSessionLocal
    from app.agents.orchestrator import AgentOrchestrator
    from app.core.redis_client import redis_client

    orch = AgentOrchestrator(redis_client, neo4j_client, chroma_client)

    async with AsyncSessionLocal() as db:
        # Agent 1: Literature Mining
        from app.agents.literature_miner import LiteratureMinerAgent
        sid = str(uuid.uuid4())
        miner = LiteratureMinerAgent(orch)
        try:
            mine_result = await miner.run(
                {"paper_id": paper_id, "pdf_path": pdf_path}, sid
            )
        except Exception as e:
            logger.error(f"Mining failed for {paper_id}: {e}")
            async with AsyncSessionLocal() as db2:
                await paper_service.update_paper_status(
                    db2, uuid.UUID(paper_id), PaperStatus.failed, error_message=str(e)
                )
            return

    # Agent 2: KG Building
    async with AsyncSessionLocal() as db:
        from app.agents.kg_builder import KGBuilderAgent
        builder = KGBuilderAgent(orch)
        sid2 = str(uuid.uuid4())
        try:
            await builder.run({
                "paper_id": paper_id,
                "entities": mine_result.get("entities", []),
                "relations": mine_result.get("relations", []),
                "metadata": mine_result.get("metadata", {}),
            }, sid2)
        except Exception as e:
            logger.warning(f"KG build partial failure: {e}")

    # Step 3: Index in ChromaDB
    async with AsyncSessionLocal() as db:
        try:
            from app.services.rag_service import rag_service
            meta = mine_result.get("metadata", {})
            abstract = meta.get("abstract", "") or ""
            if abstract:
                emb = rag_service.embed_text(abstract[:1000])
                chroma_client.add_documents(
                    ids=[paper_id],
                    embeddings=[emb],
                    documents=[abstract[:1000]],
                    metadatas=[{
                        "paper_id": paper_id,
                        "title": meta.get("title", ""),
                        "domain": meta.get("domain", ""),
                        "year": meta.get("year") or 0,
                    }],
                )
            await paper_service.update_paper_status(db, uuid.UUID(paper_id), PaperStatus.completed)
        except Exception as e:
            logger.error(f"Indexing failed: {e}")
            await paper_service.update_paper_status(
                db, uuid.UUID(paper_id), PaperStatus.completed  # still mark completed
            )


@router.post("/upload", response_model=dict, status_code=202)
async def upload_paper(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    db: AsyncSession = Depends(get_db),
):
    if not file.filename.endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are accepted")
    content = await file.read()
    size_mb = len(content) / (1024 * 1024)
    if size_mb > settings.max_upload_size_mb:
        raise HTTPException(413, f"File too large. Max {settings.max_upload_size_mb}MB")

    pdf_path, sha256 = await paper_service.save_uploaded_file(content, file.filename)
    paper_create = PaperCreate(pdf_path=pdf_path)
    paper = await paper_service.create_paper(db, paper_create)
    paper_id = str(paper.id)

    background_tasks.add_task(_process_paper_pipeline, paper_id, pdf_path)

    return {
        "paper_id": paper_id,
        "filename": file.filename,
        "size_mb": round(size_mb, 2),
        "status": "uploaded",
        "message": "Paper queued for processing. Poll /papers/{id}/status for updates.",
    }


@router.get("/", response_model=PaperListResponse)
async def list_papers(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    domain: str | None = None,
    db: AsyncSession = Depends(get_db),
):
    skip = (page - 1) * page_size
    papers, total = await paper_service.list_papers(db, skip, page_size, domain)
    return PaperListResponse(
        papers=[PaperResponse.model_validate(p) for p in papers],
        total=total, page=page, page_size=page_size,
    )


@router.get("/{paper_id}", response_model=PaperResponse)
async def get_paper(paper_id: uuid.UUID, db: AsyncSession = Depends(get_db)):
    paper = await paper_service.get_paper(db, paper_id)
    if not paper:
        raise HTTPException(404, "Paper not found")
    return PaperResponse.model_validate(paper)


@router.get("/{paper_id}/status")
async def get_paper_status(paper_id: uuid.UUID, db: AsyncSession = Depends(get_db)):
    paper = await paper_service.get_paper(db, paper_id)
    if not paper:
        raise HTTPException(404, "Paper not found")
    return {
        "paper_id": str(paper_id),
        "status": paper.processing_status,
        "title": paper.title,
        "error": paper.error_message,
    }


@router.delete("/{paper_id}")
async def delete_paper(paper_id: uuid.UUID, db: AsyncSession = Depends(get_db)):
    deleted = await paper_service.delete_paper(db, paper_id)
    if not deleted:
        raise HTTPException(404, "Paper not found")
    return {"message": "Paper deleted", "paper_id": str(paper_id)}


@router.get("/{paper_id}/entities")
async def get_paper_entities(paper_id: uuid.UUID, db: AsyncSession = Depends(get_db)):
    """Return all entities extracted from a paper, grouped by type."""
    paper = await paper_service.get_paper(db, paper_id)
    if not paper:
        raise HTTPException(404, "Paper not found")
    result = await db.execute(
        select(Entity).where(Entity.paper_id == paper_id).order_by(Entity.entity_type)
    )
    entities = result.scalars().all()
    grouped: dict = {}
    for e in entities:
        t = e.entity_type.value if hasattr(e.entity_type, 'value') else str(e.entity_type)
        grouped.setdefault(t, []).append(e.entity_name)
    return {
        "paper_id": str(paper_id),
        "title": paper.title or paper.filename,
        "total": len(entities),
        "by_type": grouped,
        "flat": [e.entity_name for e in entities],
    }


@router.get("/{paper_id}/summary")
async def get_paper_summary(paper_id: uuid.UUID, db: AsyncSession = Depends(get_db)):
    """Return full summary: metadata + entity counts + relation count."""
    paper = await paper_service.get_paper(db, paper_id)
    if not paper:
        raise HTTPException(404, "Paper not found")
    ent_result = await db.execute(select(Entity).where(Entity.paper_id == paper_id))
    entities = ent_result.scalars().all()
    rel_result = await db.execute(select(Relation).where(Relation.paper_id == paper_id))
    relations = rel_result.scalars().all()
    by_type: dict = {}
    for e in entities:
        t = e.entity_type.value if hasattr(e.entity_type, 'value') else str(e.entity_type)
        by_type.setdefault(t, []).append(e.entity_name)

    # SciBERT uses: Method, Material (=Dataset), Metric, Task, Generic, OtherScientificTerm
    def get_vals(*keys: str) -> list:
        out = []
        for k in keys:
            out.extend(by_type.get(k, []))
        return list(dict.fromkeys(out))  # deduplicate preserving order

    fname = paper.pdf_path.split('/')[-1] if paper.pdf_path else 'unknown.pdf'
    status_val = paper.processing_status.value if hasattr(paper.processing_status, 'value') else str(paper.processing_status)
    return {
        "paper_id":      str(paper_id),
        "filename":      fname,
        "title":         paper.title or fname,
        "authors":       paper.authors or [],
        "abstract":      (paper.abstract or "")[:500],
        "year":          paper.year,
        "domain":        paper.domain,
        "status":        status_val,
        "entities":      by_type,
        "entity_count":  len(entities),
        "relation_count":len(relations),
        "methods":       get_vals("Method", "METHOD", "method"),
        "datasets":      get_vals("Material", "MATERIAL", "Dataset", "DATASET", "dataset"),
        "metrics":       get_vals("Metric", "METRIC", "metric"),
        "results":       get_vals("Generic", "RESULT", "OtherScientificTerm", "result"),
        "tasks":         get_vals("Task", "TASK", "task"),
    }
