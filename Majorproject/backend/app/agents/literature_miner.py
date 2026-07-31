"""Agent 1: Literature Miner — extracts text, entities, and relations from a PDF.

Uses trained ML models:
  - SciBERT NER fine-tuned on SciERC  (F1=0.60)
  - SciBERT RE fine-tuned on SciERC   (training in progress)
"""
import asyncio
import uuid
from loguru import logger
from app.services.paper_service import paper_service
from ml.entity_extraction.inference import entity_extractor
from ml.relation_extraction.inference import relation_extractor
from app.core.database import AsyncSessionLocal
from app.models.db_models import PaperStatus, Entity, Relation

# All valid DB enum values — anything else falls back to CONCEPT
_VALID_TYPES = {"METHOD", "DATASET", "METRIC", "RESULT", "DOMAIN", "LIMITATION", "CONCEPT"}

def _safe_type(raw: str) -> str:
    """Map raw entity_type to a valid EntityTypeEnum value."""
    val = str(raw).upper().strip()
    if val in _VALID_TYPES:
        return val
    # Common aliases
    mapping = {
        "MATERIAL": "DATASET", "TASK": "DOMAIN",
        "OTHERSCIENTIFICTERM": "CONCEPT", "GENERIC": "CONCEPT",
        "OTHER": "CONCEPT", "ALGORITHM": "METHOD",
    }
    return mapping.get(val, "CONCEPT")


class LiteratureMinerAgent:
    def __init__(self, orchestrator):
        self.orchestrator = orchestrator

    async def run(self, input_data: dict, session_id: str) -> dict:
        paper_id = input_data.get("paper_id")
        pdf_path = input_data.get("pdf_path")
        if not paper_id or not pdf_path:
            raise ValueError("paper_id and pdf_path required")

        o   = self.orchestrator
        sid = session_id

        # Step 1: Extract text
        await o.stream_progress(sid, "📄 Extracting text from PDF...", 0.10)
        text, pages = paper_service.extract_text_from_pdf(pdf_path)
        if not text:
            raise RuntimeError("Could not extract text from PDF")

        # Step 2: Metadata
        await o.stream_progress(sid, "🔍 Extracting paper metadata...", 0.25)
        filename = pdf_path.split("/")[-1]
        metadata = paper_service.extract_metadata(text, filename)
        sections = paper_service.extract_sections(text)

        async with AsyncSessionLocal() as db:
            await paper_service.update_paper_status(
                db, uuid.UUID(paper_id), PaperStatus.extracting,
                title=metadata.get("title"),
                year=metadata.get("year"),
                abstract=metadata.get("abstract"),
                domain=metadata.get("domain"),
                authors=metadata.get("authors", []),
                page_count=pages,
            )

        # Step 3: SciBERT NER (fine-tuned on SciERC, F1=0.60)
        ner_model = entity_extractor.model_info
        await o.stream_progress(
            sid,
            f"🏷️  Running SciBERT NER "
            f"({'fine-tuned SciERC' if ner_model.get('using_trained_model') else 'heuristic'})...",
            0.45,
        )
        await asyncio.sleep(0.05)
        entities = entity_extractor.extract(text)
        logger.info(
            f"[{paper_id}] NER: {len(entities)} entities "
            f"(model={ner_model.get('model', 'heuristic')})"
        )

        # Step 4: SciBERT RE
        re_model = relation_extractor.model_info
        await o.stream_progress(
            sid,
            f"🔗 Extracting relations "
            f"({'SciBERT-RE' if re_model.get('using_trained_model') else 'heuristic'})...",
            0.65,
        )
        await asyncio.sleep(0.05)
        relations = relation_extractor.extract(text, entities)
        logger.info(
            f"[{paper_id}] RE: {len(relations)} relations "
            f"(model={re_model.get('model', 'heuristic')})"
        )

        # Step 5: Persist entities
        await o.stream_progress(sid, "💾 Saving entities to database...", 0.82)
        saved = 0
        async with AsyncSessionLocal() as db:
            for ent in entities[:100]:  # save up to 100 entities
                try:
                    safe_t = _safe_type(ent.get("entity_type", "CONCEPT"))
                    db.add(Entity(
                        paper_id=uuid.UUID(paper_id),
                        entity_type=safe_t,
                        entity_name=str(ent.get("entity_name", ""))[:200],
                        normalized_name=(ent.get("normalized_name") or ent.get("entity_name", "").lower())[:200],
                        context=(ent.get("context") or "")[:500],
                        confidence=float(ent.get("confidence", 0.8)),
                        char_start=ent.get("char_start"),
                        char_end=ent.get("char_end"),
                    ))
                    saved += 1
                except Exception as exc:
                    logger.warning(f"Entity save error (skipping): {exc}")
            try:
                await db.commit()
                logger.info(f"[{paper_id}] Saved {saved} entities to DB")
            except Exception as exc:
                logger.error(f"DB commit error: {exc}")
                await db.rollback()

        await o.stream_progress(sid, "✅ Literature mining complete!", 1.0)

        return {
            "paper_id":        paper_id,
            "metadata":        metadata,
            "sections":        list(sections.keys()),
            "entities_count":  len(entities),
            "relations_count": len(relations),
            "entities":        entities[:20],
            "relations":       relations[:20],
            "ml_models_used": {
                "ner": ner_model.get("model"),
                "ner_source": "scibert_scierc_finetuned" if ner_model.get("using_trained_model") else "heuristic",
                "re":  re_model.get("model"),
                "re_source":  "scibert_scierc_finetuned" if re_model.get("using_trained_model") else "heuristic",
            },
        }
