"""
Domain Research API — one endpoint does everything:
GET /domain/analyze?domain=NLP&max_papers=40
→ fetches papers from arXiv + Semantic Scholar + CrossRef + PubMed + CORE
→ detects gaps (up to 30)
→ returns proposals for each gap
"""
from fastapi import APIRouter, Query, HTTPException
from app.services.paper_fetcher import fetch_papers_from_all_sources
from app.services.smart_research_service import analyze_gaps, generate_proposal

router = APIRouter(prefix="/domain", tags=["Domain Research"])

SUPPORTED_DOMAINS = [
    "NLP", "LLMs", "Computer Vision", "Generative AI", "Healthcare AI",
    "Cybersecurity", "Robotics", "Edge AI", "Autonomous Systems", "Data Science",
    "Federated Learning", "Explainable AI", "Graph Neural Networks",
    "Reinforcement Learning", "Multimodal AI", "Time Series",
    "Drug Discovery", "Climate AI", "Speech Recognition", "Bioinformatics",
    "Quantum Computing", "Medical Imaging", "Autonomous Driving",
    "Natural Language Processing", "Deep Learning", "Machine Learning",
]


@router.get("/domains")
async def list_domains():
    return {"domains": SUPPORTED_DOMAINS}


@router.get("/analyze")
async def analyze_domain(
    domain: str = Query(..., description="Research domain e.g. 'NLP', 'Computer Vision'"),
    max_papers: int = Query(40, ge=5, le=150, description="How many papers to fetch total"),
    max_gaps: int = Query(30, ge=5, le=50, description="Max research gaps to return"),
    sources: str = Query("arxiv,semantic_scholar,crossref,pubmed,core",
                         description="Comma-separated sources"),
):
    """
    Full pipeline — fetches from ALL real sources, not just arXiv:
    1. Fetch latest papers (arXiv + Semantic Scholar + CrossRef/IEEE + PubMed + CORE)
    2. Analyse them for research gaps
    3. Generate a complete proposal for EACH gap
    Returns papers + gaps + proposals in one response.
    """
    if not domain.strip():
        raise HTTPException(400, "domain cannot be empty")

    source_list = [s.strip() for s in sources.split(",") if s.strip()]

    # Step 1 — fetch from ALL sources in parallel
    papers = await fetch_papers_from_all_sources(
        query=domain.strip(),
        max_total=max_papers,
        sources=source_list,
    )

    if not papers:
        raise HTTPException(
            503,
            f"Could not fetch papers for domain '{domain}'. "
            "Check internet connection."
        )

    # Convert to format smart_research_service expects
    formatted = []
    for p in papers:
        abstract = p.get("abstract", "") or ""
        text = (p.get("title", "") + " " + abstract).lower()

        # Extract methods/datasets/limitations from text heuristically
        method_kw  = ["transformer","bert","gpt","lstm","cnn","rnn","attention",
                      "diffusion","gan","vae","graph neural","reinforcement",
                      "federated","contrastive","zero-shot","few-shot",
                      "xgboost","random forest","svm","resnet","vit","clip"]
        dataset_kw = ["dataset","benchmark","corpus","squad","imagenet","coco",
                      "glue","mmlu","cifar","mnist","wikitext","pubmed",
                      "commoncrawl","laion","openimages","voc","ade20k"]
        limit_kw   = ["limitation","future work","not considered","lack of",
                      "does not","cannot","limited","however","drawback",
                      "challenging","open problem","remains unclear"]
        fw_kw      = ["future","can be extended","open question","promising",
                      "potential direction","further research","worth exploring"]

        methods   = [m for m in method_kw if m in text]
        datasets  = [d for d in dataset_kw if d in text]

        # Extract limitation sentences
        sentences = [s.strip() for s in abstract.split(".") if len(s.strip()) > 20]
        limitations = [s for s in sentences
                       if any(kw in s.lower() for kw in limit_kw)][:3]
        future_work = [s for s in sentences
                       if any(kw in s.lower() for kw in fw_kw)][:2]

        formatted.append({
            "title":       p.get("title", ""),
            "authors":     p.get("authors", []),
            "year":        p.get("year", "2024"),
            "url":         p.get("url", ""),
            "abstract":    abstract[:500],
            "source":      p.get("source", "arXiv"),
            "venue":       p.get("venue", ""),
            "doi":         p.get("doi", ""),
            "methods":     methods,
            "datasets":    datasets,
            "limitations": limitations,
            "future_work": future_work,
        })

    # Step 2 — analyse gaps (up to max_gaps)
    gaps = analyze_gaps(formatted, domain, max_gaps=max_gaps)

    # Step 3 — generate full proposal for EVERY gap
    proposals = []
    for gap in gaps:
        proposal = generate_proposal(gap, domain, formatted)
        proposal["gap_rank"]  = gap["rank"]
        proposal["gap_score"] = gap["confidence_score"]
        proposals.append(proposal)

    # Source breakdown
    source_counts: dict[str, int] = {}
    for p in papers:
        src = p.get("source", "Unknown")
        source_counts[src] = source_counts.get(src, 0) + 1

    return {
        "domain":         domain,
        "papers_fetched": len(papers),
        "paper_sources":  source_counts,
        "gaps_found":     len(gaps),
        "proposals_count": len(proposals),
        "papers": [
            {
                "title":    p["title"],
                "authors":  p["authors"],
                "year":     p["year"],
                "url":      p["url"],
                "source":   p["source"],
                "venue":    p["venue"],
                "abstract": p["abstract"][:300] + "…" if len(p["abstract"]) > 300 else p["abstract"],
                "methods":  p["methods"],
                "datasets": p["datasets"],
            }
            for p in formatted[:50]
        ],
        "gaps":      gaps,
        "proposals": proposals,
    }


@router.get("/papers")
async def get_domain_papers(
    domain: str = Query(...),
    max_papers: int = Query(40, ge=5, le=150),
    sources: str = Query("arxiv,semantic_scholar,crossref,pubmed,core"),
):
    """Fetch papers from all sources for a domain."""
    source_list = [s.strip() for s in sources.split(",") if s.strip()]
    papers = await fetch_papers_from_all_sources(
        query=domain, max_total=max_papers, sources=source_list
    )
    source_counts: dict[str, int] = {}
    for p in papers:
        src = p.get("source", "Unknown")
        source_counts[src] = source_counts.get(src, 0) + 1
    return {
        "domain": domain,
        "count":  len(papers),
        "sources": source_counts,
        "papers": papers,
    }


@router.get("/gaps")
async def get_domain_gaps(
    domain: str = Query(...),
    max_papers: int = Query(40, ge=5, le=150),
    max_gaps: int = Query(30, ge=5, le=50),
):
    """Fetch papers from all sources + detect gaps."""
    papers = await fetch_papers_from_all_sources(
        query=domain, max_total=max_papers,
        sources=["arxiv", "semantic_scholar", "crossref", "pubmed", "core"],
    )
    # format papers
    formatted = [{"title": p.get("title",""), "authors": p.get("authors",[]),
                  "year": p.get("year",""), "url": p.get("url",""),
                  "abstract": p.get("abstract",""), "source": p.get("source",""),
                  "methods": [], "datasets": [], "limitations": [], "future_work": []}
                 for p in papers]
    gaps = analyze_gaps(formatted, domain, max_gaps=max_gaps)
    return {"domain": domain, "papers_fetched": len(papers), "gaps_found": len(gaps), "gaps": gaps}
