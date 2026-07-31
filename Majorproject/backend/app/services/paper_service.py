import os
import uuid
import hashlib
import asyncio
from pathlib import Path
from typing import Optional
import aiofiles
import fitz  # PyMuPDF
from loguru import logger
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func
from app.models.db_models import Paper, Entity, PaperStatus
from app.models.schemas import PaperCreate, PaperResponse
from app.core.config import settings


class PaperService:
    async def save_uploaded_file(self, file_content: bytes, filename: str) -> tuple[str, str]:
        """Save PDF and return (path, sha256_hash)."""
        upload_dir = Path(settings.upload_dir)
        upload_dir.mkdir(parents=True, exist_ok=True)
        paper_id = str(uuid.uuid4())
        safe_name = f"{paper_id}_{filename.replace(' ', '_')}"
        file_path = str(upload_dir / safe_name)
        async with aiofiles.open(file_path, "wb") as f:
            await f.write(file_content)
        sha256 = hashlib.sha256(file_content).hexdigest()
        return file_path, sha256

    def extract_text_from_pdf(self, pdf_path: str) -> tuple[str, int]:
        """Extract full text + page count using PyMuPDF."""
        try:
            doc = fitz.open(pdf_path)
            pages = doc.page_count
            text_parts = []
            for page in doc:
                text_parts.append(page.get_text("text"))
            doc.close()
            return "\n".join(text_parts), pages
        except Exception as e:
            logger.error(f"PDF extraction failed for {pdf_path}: {e}")
            return "", 0

    def extract_metadata(self, text: str, filename: str = "") -> dict:
        """Heuristic metadata extraction from text."""
        import re
        lines = [l.strip() for l in text.split("\n") if l.strip()]

        # Title: usually the first 1-3 non-trivial lines
        title = ""
        for line in lines[:10]:
            if len(line) > 20 and not line.startswith("http") and not any(
                c.isdigit() for c in line[:5]
            ):
                title = line
                break

        # Year: 4-digit number in range 1990-2030
        year_match = re.search(r"\b(199[0-9]|20[0-2][0-9])\b", text[:3000])
        year = int(year_match.group()) if year_match else None

        # Abstract: paragraph after "Abstract" keyword
        abstract = ""
        abs_match = re.search(
            r"abstract[:\s\n]+(.{100,2000}?)(?=\n\n|\nintroduction|\n1\.)", text[:5000],
            re.IGNORECASE | re.DOTALL
        )
        if abs_match:
            abstract = abs_match.group(1).strip().replace("\n", " ")

        # Domain heuristic — weight title + abstract (3×) over full text body
        domain_keywords = {
            "Natural Language Processing": [
                "nlp", "language model", "bert", "gpt", "transformer", "text", "translation",
                "summarization", "question answering", "sentiment", "tokenization", "attention",
                "sequence", "natural language", "language understanding", "masked language",
            ],
            "Computer Vision": [
                "image classification", "object detection", "segmentation", "vision",
                "convolutional", "image recognition", "visual", "pixel", "bounding box",
            ],
            "Graph Neural Networks": [
                "graph neural", "gnn", "node classification", "link prediction",
                "graphsage", "graph convolutional", "graph attention", "knowledge graph",
            ],
            "Reinforcement Learning": [
                "reinforcement learning", "reward", "policy gradient", "q-learning",
                "markov decision", "actor-critic", "exploration",
            ],
            "Knowledge Graphs": [
                "knowledge graph", "relation extraction", "ontology", "entity linking",
                "triple", "rdf", "sparql",
            ],
            "Machine Learning": [
                "machine learning", "classification", "regression", "xgboost",
                "random forest", "gradient boosting", "feature engineering",
            ],
        }
        # Build weighted scoring: title+abstract get 3× weight, rest of text 1×
        title_abs = (title + " " + abstract).lower()
        full_body  = text[:8000].lower()
        domain = "Machine Learning"
        max_score = 0
        for d, kws in domain_keywords.items():
            score = (sum(3 for kw in kws if kw in title_abs) +
                     sum(1 for kw in kws if kw in full_body))
            if score > max_score:
                max_score = score
                domain = d

        # Authors: look for author-like patterns after title
        authors = []
        author_section = text[:2000]
        author_pattern = re.findall(r"\b([A-Z][a-z]+ [A-Z][a-z]+)\b", author_section)
        for name in author_pattern[:8]:
            if name not in [title] and len(name.split()) == 2:
                authors.append({"name": name})

        return {
            "title": title or filename.replace(".pdf", ""),
            "year": year,
            "abstract": abstract,
            "domain": domain,
            "authors": authors[:8],
            "keywords": [],
        }

    def extract_sections(self, text: str) -> dict[str, str]:
        """Split paper into sections using heading detection."""
        import re
        section_patterns = {
            "introduction": r"(?:^|\n)(?:\d+\.?\s+)?introduction\s*\n",
            "related_work": r"(?:^|\n)(?:\d+\.?\s+)?related\s+work\s*\n",
            "methodology": r"(?:^|\n)(?:\d+\.?\s+)?(?:method|methodology|approach|proposed)\s*\n",
            "experiments": r"(?:^|\n)(?:\d+\.?\s+)?(?:experiment|evaluation|results)\s*\n",
            "conclusion": r"(?:^|\n)(?:\d+\.?\s+)?conclusion\s*\n",
            "future_work": r"(?:^|\n)(?:\d+\.?\s+)?(?:future|limitation)\s*\n",
        }
        text_lower = text.lower()
        positions = {}
        for section, pattern in section_patterns.items():
            match = re.search(pattern, text_lower)
            if match:
                positions[section] = match.start()

        sorted_sections = sorted(positions.items(), key=lambda x: x[1])
        sections = {}
        for i, (sec_name, start_pos) in enumerate(sorted_sections):
            end_pos = sorted_sections[i + 1][1] if i + 1 < len(sorted_sections) else len(text)
            sections[sec_name] = text[start_pos:end_pos][:3000].strip()

        return sections

    async def create_paper(self, db: AsyncSession, paper_create: PaperCreate) -> Paper:
        paper = Paper(
            title=getattr(paper_create, 'title', None),
            authors=getattr(paper_create, 'authors', []) or [],
            abstract=getattr(paper_create, 'abstract', None),
            year=getattr(paper_create, 'year', None),
            domain=getattr(paper_create, 'domain', None),
            keywords=getattr(paper_create, 'keywords', []) or [],
            pdf_path=paper_create.pdf_path,
            processing_status="uploaded",
        )
        db.add(paper)
        await db.commit()
        await db.refresh(paper)
        return paper

    async def update_paper_status(
        self, db: AsyncSession, paper_id: uuid.UUID, status: PaperStatus,
        error_message: Optional[str] = None, **extra_fields
    ):
        result = await db.execute(select(Paper).where(Paper.id == paper_id))
        paper = result.scalar_one_or_none()
        if paper:
            paper.processing_status = status
            if error_message:
                paper.error_message = error_message
            for k, v in extra_fields.items():
                setattr(paper, k, v)
            await db.commit()

    async def get_paper(self, db: AsyncSession, paper_id: uuid.UUID) -> Optional[Paper]:
        result = await db.execute(select(Paper).where(Paper.id == paper_id))
        return result.scalar_one_or_none()

    async def list_papers(
        self, db: AsyncSession, skip: int = 0, limit: int = 20, domain: Optional[str] = None
    ) -> tuple[list[Paper], int]:
        query = select(Paper).order_by(Paper.upload_at.desc())
        count_query = select(func.count()).select_from(Paper)
        if domain:
            query = query.where(Paper.domain == domain)
            count_query = count_query.where(Paper.domain == domain)
        query = query.offset(skip).limit(limit)
        result = await db.execute(query)
        count_result = await db.execute(count_query)
        return result.scalars().all(), count_result.scalar()

    async def delete_paper(self, db: AsyncSession, paper_id: uuid.UUID) -> bool:
        result = await db.execute(select(Paper).where(Paper.id == paper_id))
        paper = result.scalar_one_or_none()
        if paper:
            # Delete file
            if paper.pdf_path and os.path.exists(paper.pdf_path):
                os.remove(paper.pdf_path)
            await db.delete(paper)
            await db.commit()
            return True
        return False


paper_service = PaperService()
