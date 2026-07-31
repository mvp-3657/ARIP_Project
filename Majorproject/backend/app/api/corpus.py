"""
Corpus API — multi-paper batch processing + opportunity detection.
"""
import uuid
import os
from fastapi import APIRouter, UploadFile, File, BackgroundTasks, Depends, HTTPException
from fastapi.responses import JSONResponse
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from loguru import logger

from app.core.database import get_db, AsyncSessionLocal
from app.services.paper_service import paper_service
from app.services.corpus_service import corpus_service
from app.models.db_models import Paper, PaperStatus, Entity
from ml.entity_extraction.inference import entity_extractor

router = APIRouter(prefix="/corpus", tags=["Corpus"])


# ─── In-memory corpus analysis cache (paper_id -> analysis) ───
_corpus_cache: dict[str, dict] = {}


async def _process_single_paper(paper_id: str, pdf_path: str):
    """Background: extract text → analyze → store entities → cache analysis."""
    async with AsyncSessionLocal() as db:
        try:
            # 1. Extract text
            text, pages = paper_service.extract_text_from_pdf(pdf_path)
            if not text.strip():
                await paper_service.update_paper_status(db, uuid.UUID(paper_id), PaperStatus.failed, error_message="Could not extract text")
                return

            # 2. Extract metadata
            filename = os.path.basename(pdf_path)
            metadata = paper_service.extract_metadata(text, filename)

            # 3. Update paper record with metadata
            await paper_service.update_paper_status(
                db, uuid.UUID(paper_id), PaperStatus.extracting,
                title=metadata.get("title"),
                year=metadata.get("year"),
                abstract=metadata.get("abstract"),
                domain=metadata.get("domain"),
                authors=metadata.get("authors", []),
                page_count=pages,
            )

            # 4. Per-paper corpus analysis (methods, datasets, contributions, etc.)
            analysis = corpus_service.analyze_paper_text(text, metadata)
            analysis["paper_id"] = paper_id
            _corpus_cache[paper_id] = analysis

            # 5. Entity extraction
            entities = entity_extractor.extract(text, max_length=12000)
            for ent in entities[:60]:
                db_ent = Entity(
                    paper_id=uuid.UUID(paper_id),
                    entity_type=ent.get("entity_type", "CONCEPT"),
                    entity_name=ent.get("entity_name", "")[:200],
                    normalized_name=(ent.get("normalized_name") or ent.get("entity_name", "").lower())[:200],
                    context=(ent.get("context") or "")[:500],
                    confidence=float(ent.get("confidence", 0.8)),
                )
                db.add(db_ent)

            await paper_service.update_paper_status(db, uuid.UUID(paper_id), PaperStatus.completed)
            logger.info(f"✅ Paper {paper_id[:8]} processed: {len(entities)} entities, analysis cached")

        except Exception as e:
            logger.error(f"Paper processing failed {paper_id}: {e}")
            await paper_service.update_paper_status(
                db, uuid.UUID(paper_id), PaperStatus.failed, error_message=str(e)
            )


@router.post("/upload")
async def upload_papers(
    background_tasks: BackgroundTasks,
    files: list[UploadFile] = File(...),
    db: AsyncSession = Depends(get_db),
):
    """Upload 1–20 PDFs. Each is processed in background."""
    if len(files) > 20:
        raise HTTPException(400, "Max 20 papers per upload")

    results = []
    from app.models.schemas import PaperCreate
    for file in files:
        if not file.filename.endswith(".pdf"):
            results.append({"filename": file.filename, "error": "Not a PDF"})
            continue
        content = await file.read()
        if len(content) > 60 * 1024 * 1024:
            results.append({"filename": file.filename, "error": "File too large (max 60MB)"})
            continue

        pdf_path, sha256 = await paper_service.save_uploaded_file(content, file.filename)
        paper = await paper_service.create_paper(db, PaperCreate(pdf_path=pdf_path))
        paper_id = str(paper.id)
        background_tasks.add_task(_process_single_paper, paper_id, pdf_path)

        results.append({
            "paper_id": paper_id,
            "filename": file.filename,
            "size_kb":  round(len(content) / 1024, 1),
            "status":   "queued",
        })

    return {"uploaded": len(results), "papers": results}


@router.get("/papers")
async def list_all_papers(db: AsyncSession = Depends(get_db)):
    """Return all papers with their per-paper analysis if available."""
    result = await db.execute(
        select(Paper).order_by(Paper.upload_at.desc())
    )
    papers = result.scalars().all()

    out = []
    for p in papers:
        analysis = _corpus_cache.get(str(p.id), {})
        out.append({
            "paper_id":      str(p.id),
            "title":         p.title or analysis.get("title", "Processing..."),
            "domain":        p.domain or analysis.get("domain", "Unknown"),
            "year":          p.year or analysis.get("year"),
            "abstract":      (p.abstract or "")[:400],
            "status":        p.processing_status,
            "page_count":    p.page_count,
            "methods":       analysis.get("methods", []),
            "datasets":      analysis.get("datasets", []),
            "metrics":       analysis.get("metrics", []),
            "key_contributions": analysis.get("key_contributions", []),
            "limitations":   analysis.get("limitations", []),
            "key_results":   analysis.get("key_results", []),
            "research_questions": analysis.get("research_questions", []),
        })
    return {"papers": out, "total": len(out)}


@router.get("/paper/{paper_id}")
async def get_paper_analysis(paper_id: str, db: AsyncSession = Depends(get_db)):
    """Get full analysis for a specific paper."""
    paper = await paper_service.get_paper(db, uuid.UUID(paper_id))
    if not paper:
        raise HTTPException(404, "Paper not found")

    # Get entities from DB
    ent_result = await db.execute(
        select(Entity).where(Entity.paper_id == uuid.UUID(paper_id)).limit(80)
    )
    entities = ent_result.scalars().all()

    analysis = _corpus_cache.get(paper_id, {})
    return {
        "paper_id":      paper_id,
        "title":         paper.title or "Processing...",
        "domain":        paper.domain,
        "year":          paper.year,
        "abstract":      paper.abstract or "",
        "page_count":    paper.page_count,
        "status":        paper.processing_status,
        "methods":       analysis.get("methods", []),
        "datasets":      analysis.get("datasets", []),
        "metrics":       analysis.get("metrics", []),
        "key_contributions": analysis.get("key_contributions", []),
        "limitations":   analysis.get("limitations", []),
        "key_results":   analysis.get("key_results", []),
        "research_questions": analysis.get("research_questions", []),
        "entities": [
            {
                "type":       e.entity_type,
                "name":       e.entity_name,
                "confidence": round(e.confidence, 2),
            }
            for e in entities
        ],
    }


@router.get("/opportunities")
async def get_corpus_opportunities(db: AsyncSession = Depends(get_db)):
    """Run cross-paper analysis to detect gaps and research opportunities."""
    analyses = list(_corpus_cache.values())

    # Also try to load from DB papers without cached analysis
    if not analyses:
        result = await db.execute(
            select(Paper).where(Paper.processing_status == PaperStatus.completed).limit(50)
        )
        papers = result.scalars().all()
        for p in papers:
            ents = await db.execute(
                select(Entity).where(Entity.paper_id == p.id).limit(30)
            )
            entity_list = ents.scalars().all()
            method_entities  = [e.entity_name for e in entity_list if e.entity_type == "METHOD"]
            dataset_entities = [e.entity_name for e in entity_list if e.entity_type == "DATASET"]
            fallback = {
                "paper_id": str(p.id),
                "title":    p.title or "Untitled",
                "domain":   p.domain or "Machine Learning",
                "year":     p.year,
                "methods":  method_entities,
                "datasets": dataset_entities,
                "metrics":  [],
                "key_contributions": [],
                "limitations": [],
                "key_results": [],
                "research_questions": [],
            }
            analyses.append(fallback)

    result = await corpus_service.detect_corpus_opportunities(db, analyses)
    return result


@router.delete("/paper/{paper_id}")
async def delete_paper(paper_id: str, db: AsyncSession = Depends(get_db)):
    deleted = await paper_service.delete_paper(db, uuid.UUID(paper_id))
    _corpus_cache.pop(paper_id, None)
    if not deleted:
        raise HTTPException(404, "Paper not found")
    return {"message": "Deleted", "paper_id": paper_id}


@router.delete("/all")
async def delete_all_papers(db: AsyncSession = Depends(get_db)):
    """Wipe entire corpus — all papers, entities, and cache."""
    result = await db.execute(select(Paper))
    papers = result.scalars().all()
    count = 0
    for p in papers:
        if p.pdf_path and os.path.exists(p.pdf_path):
            try:
                os.remove(p.pdf_path)
            except Exception:
                pass
        await db.delete(p)
        count += 1
    await db.commit()
    _corpus_cache.clear()
    return {"message": f"Deleted {count} papers and cleared cache"}
