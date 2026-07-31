"""
Agent 3: Gap Finder — detects research gaps using real papers + GraphSAGE.
Fetches live papers from arXiv, Semantic Scholar, CrossRef, PubMed, CORE.
"""
import asyncio
import uuid
import re
from loguru import logger
from ml.gap_detection.inference import gap_detector
from app.core.database import AsyncSessionLocal
from app.models.db_models import ResearchGap, GapStatusEnum
from app.services.paper_fetcher import fetch_papers_from_all_sources


def _extract_gaps_from_papers(papers: list[dict], domain: str, limit: int) -> list[dict]:
    """
    Derive research gaps by analysing what methods/datasets/combinations
    appear infrequently across the fetched papers.
    """
    from collections import Counter

    method_counter  = Counter()
    dataset_counter = Counter()
    combo_counter   = Counter()

    method_kw  = ["transformer","bert","gpt","lstm","cnn","rnn","attention","diffusion",
                  "gan","vae","graph neural","reinforcement","federated","contrastive",
                  "zero-shot","few-shot","multi-modal","rag","fine-tun"]
    dataset_kw = ["dataset","benchmark","corpus","squad","imagenet","coco","glue","mmlu",
                  "cifar","mnist","wikitext","commoncrawl","laion","openimages"]

    paper_methods  = []
    paper_datasets = []

    for p in papers:
        text = (p.get("title","") + " " + p.get("abstract","")).lower()
        pm, pd_ = [], []
        for m in method_kw:
            if m in text:
                method_counter[m] += 1
                pm.append(m)
        for d in dataset_kw:
            if d in text:
                dataset_counter[d] += 1
                pd_.append(d)
        # Count method×dataset combos
        for m in pm:
            for d in pd_:
                combo_counter[(m, d)] += 1
        paper_methods.append(pm)
        paper_datasets.append(pd_)

    total = len(papers) or 1

    gaps = []

    # Gap type 1: rare method–dataset combos (appear in <10% papers)
    all_methods  = set(m for ms in paper_methods for m in ms)
    all_datasets = set(d for ds in paper_datasets for d in ds)

    for m in list(all_methods)[:8]:
        for d in list(all_datasets)[:8]:
            count = combo_counter.get((m, d), 0)
            if count < max(1, total * 0.10):
                conf = round(0.95 - count / total, 3)
                gaps.append({
                    "gap_id":          f"gap_{domain.replace(' ','_')}_{len(gaps)}",
                    "domain":          domain,
                    "gap_type":        "Method-Dataset Gap",
                    "description":     (
                        f"No paper in recent {domain} literature applies "
                        f"'{m.title()}' on '{d.title()}' datasets. "
                        f"Only {count}/{total} papers address this combination."
                    ),
                    "confidence_score": conf,
                    "evidence_nodes":  [{"method": m, "dataset": d, "count": count}],
                    "detection_method": "Frequency Analysis on Real Papers",
                    "model_source":    "real_papers",
                    "rank":            len(gaps) + 1,
                    "supporting_papers": [p["title"] for p in papers
                                          if m in (p.get("title","") +
                                                   p.get("abstract","")).lower()][:3],
                })

    # Gap type 2: emerging topics with low coverage
    emerging = ["explainability", "fairness", "robustness", "low-resource",
                "cross-lingual", "multilingual", "privacy", "efficiency",
                "real-time", "edge deployment", "continual learning"]
    for topic in emerging:
        count = sum(1 for p in papers
                    if topic in (p.get("title","") + p.get("abstract","")).lower())
        if count < max(1, total * 0.08):
            conf = round(0.88 - count / total, 3)
            gaps.append({
                "gap_id":          f"gap_{domain.replace(' ','_')}_emg_{len(gaps)}",
                "domain":          domain,
                "gap_type":        "Emerging Topic Gap",
                "description":     (
                    f"'{topic.title()}' is underexplored in {domain}. "
                    f"Only {count} out of {total} recent papers address this aspect."
                ),
                "confidence_score": max(0.5, conf),
                "evidence_nodes":  [{"topic": topic, "coverage": count, "total": total}],
                "detection_method": "Coverage Analysis on Real Papers",
                "model_source":    "real_papers",
                "rank":            len(gaps) + 1,
                "supporting_papers": [],
            })

    # Sort by confidence desc, return up to limit
    gaps.sort(key=lambda x: x["confidence_score"], reverse=True)
    return gaps[:limit]


class GapFinderAgent:
    def __init__(self, orchestrator):
        self.orchestrator = orchestrator

    async def run(self, input_data: dict, session_id: str) -> dict:
        domain = input_data.get("domain", "Natural Language Processing")
        limit  = int(input_data.get("limit", 30))   # default 30, no hard cap
        o      = self.orchestrator
        sid    = session_id

        await o.stream_progress(sid, f"🌐 Fetching real papers for: {domain}...", 0.05)

        # ── Step 1: Fetch real papers from all sources ─────────────────────
        papers = await fetch_papers_from_all_sources(
            query=domain,
            max_total=150,      # fetch up to 150 papers
            sources=["arxiv", "semantic_scholar", "crossref", "pubmed", "core"],
        )
        await o.stream_progress(
            sid,
            f"📚 Fetched {len(papers)} real papers from arXiv, Semantic Scholar, "
            f"CrossRef, PubMed, CORE",
            0.30,
        )
        logger.info(f"[{session_id}] Fetched {len(papers)} papers for '{domain}'")

        # ── Step 2: Extract gaps from real papers ──────────────────────────
        await o.stream_progress(sid, "🔬 Analysing gaps in fetched literature...", 0.45)
        real_gaps = _extract_gaps_from_papers(papers, domain, limit=limit)
        logger.info(f"[{session_id}] Extracted {len(real_gaps)} gaps from real papers")

        # ── Step 3: GraphSAGE gaps (additional structural gaps) ────────────
        await o.stream_progress(sid, "🧠 Running GraphSAGE link prediction...", 0.60)
        neo4j_client = getattr(o, "neo4j", None)
        model_info   = gap_detector.model_info
        ml_gaps      = gap_detector.detect_gaps(
            domain, neo4j_client=neo4j_client, top_k=limit
        )
        logger.info(f"[{session_id}] GraphSAGE found {len(ml_gaps)} structural gaps")

        # ── Step 4: Merge & deduplicate ────────────────────────────────────
        all_gaps  = real_gaps + ml_gaps
        # deduplicate by description prefix
        seen_desc = set()
        final_gaps = []
        for g in all_gaps:
            key = g.get("description","")[:60].lower()
            if key not in seen_desc:
                seen_desc.add(key)
                final_gaps.append(g)

        # Re-rank merged list
        final_gaps.sort(key=lambda x: x.get("confidence_score", 0), reverse=True)
        final_gaps = final_gaps[:limit]

        # Re-number ranks
        for i, g in enumerate(final_gaps):
            g["rank"] = i + 1

        await o.stream_progress(sid, f"📋 {len(final_gaps)} gaps found. Saving...", 0.80)

        # ── Step 5: Persist to DB ──────────────────────────────────────────
        saved_ids = []
        async with AsyncSessionLocal() as db:
            for gap in final_gaps:
                try:
                    db_gap = ResearchGap(
                        id=uuid.uuid4(),
                        domain=gap.get("domain", domain),
                        gap_title=gap.get("description", "Research gap")[:200],
                        gap_description=gap.get("description", "")[:1000],
                        confidence_score=float(gap.get("confidence_score", 0.5)),
                        innovation_potential=float(gap.get("confidence_score", 0.5)) * 0.9,
                        supporting_evidence=gap.get("evidence_nodes", []),
                        status=GapStatusEnum.detected,
                        session_id=uuid.UUID(session_id) if session_id else None,
                    )
                    db.add(db_gap)
                    saved_ids.append(str(db_gap.id))
                except Exception as exc:
                    logger.warning(f"Gap save error: {exc}")
            await db.commit()

        await o.stream_progress(sid, "✅ Gap detection complete!", 1.0)

        # Paper source summary
        source_counts = {}
        for p in papers:
            src = p.get("source","Unknown")
            source_counts[src] = source_counts.get(src, 0) + 1

        return {
            "domain":           domain,
            "gaps_detected":    len(final_gaps),
            "gap_ids":          saved_ids,
            "top_gap":          final_gaps[0] if final_gaps else None,
            "gaps":             final_gaps,
            "papers_fetched":   len(papers),
            "paper_sources":    source_counts,
            "ml_model": {
                "name":     "GraphSAGE + Real Paper Analysis",
                "roc_auc":  model_info.get("test_roc_auc"),
                "f1":       model_info.get("test_f1"),
                "source":   "real_papers + graphsage",
            },
        }
