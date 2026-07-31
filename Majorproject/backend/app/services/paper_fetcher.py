"""
ARIP — Real Paper Fetcher
Fetches papers from: arXiv, Semantic Scholar, CrossRef, PubMed
No API key needed for most sources.
"""
import httpx
import asyncio
import re
from loguru import logger
from typing import Optional

# ── Constants ─────────────────────────────────────────────────────────────────
ARXIV_API      = "https://export.arxiv.org/api/query"
SEMANTIC_API   = "https://api.semanticscholar.org/graph/v1/paper/search"
CROSSREF_API   = "https://api.crossref.org/works"
PUBMED_SEARCH  = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
PUBMED_FETCH   = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
CORE_API       = "https://api.core.ac.uk/v3/search/works"

HEADERS = {
    "User-Agent": "ARIP/1.0 (Autonomous Research Intelligence Platform; research use)",
    "Accept": "application/json",
}

# ── arXiv fetcher ─────────────────────────────────────────────────────────────
async def fetch_arxiv(query: str, max_results: int = 25) -> list[dict]:
    params = {
        "search_query": f"all:{query}",
        "start": 0,
        "max_results": max_results,
        "sortBy": "submittedDate",
        "sortOrder": "descending",
    }
    papers = []
    try:
        async with httpx.AsyncClient(timeout=15) as client:
            r = await client.get(ARXIV_API, params=params)
            r.raise_for_status()
            text = r.text
            # Parse Atom XML
            entries = re.findall(r"<entry>(.*?)</entry>", text, re.DOTALL)
            for entry in entries:
                title   = re.search(r"<title>(.*?)</title>", entry, re.DOTALL)
                summary = re.search(r"<summary>(.*?)</summary>", entry, re.DOTALL)
                authors = re.findall(r"<name>(.*?)</name>", entry)
                arxiv_id= re.search(r"<id>(.*?)</id>", entry)
                pub_date= re.search(r"<published>(.*?)</published>", entry)
                cat     = re.findall(r'term="([^"]+)"', entry)
                if title:
                    papers.append({
                        "title":    title.group(1).strip().replace("\n", " "),
                        "abstract": summary.group(1).strip().replace("\n", " ") if summary else "",
                        "authors":  authors[:5],
                        "year":     pub_date.group(1)[:4] if pub_date else "2024",
                        "source":   "arXiv",
                        "url":      arxiv_id.group(1).strip() if arxiv_id else "",
                        "domain":   cat[0] if cat else query,
                        "venue":    "arXiv Preprint",
                    })
    except Exception as e:
        logger.warning(f"arXiv fetch failed: {e}")
    return papers


# ── Semantic Scholar fetcher ───────────────────────────────────────────────────
async def fetch_semantic_scholar(query: str, limit: int = 25) -> list[dict]:
    params = {
        "query":  query,
        "limit":  min(limit, 100),
        "fields": "title,abstract,authors,year,venue,externalIds,openAccessPdf,citationCount",
        "sort":   "relevance",
    }
    papers = []
    try:
        async with httpx.AsyncClient(timeout=15, headers=HEADERS) as client:
            r = await client.get(SEMANTIC_API, params=params)
            r.raise_for_status()
            data = r.json()
            for p in data.get("data", []):
                eids = p.get("externalIds") or {}
                papers.append({
                    "title":    p.get("title", ""),
                    "abstract": p.get("abstract", ""),
                    "authors":  [a.get("name","") for a in (p.get("authors") or [])[:5]],
                    "year":     str(p.get("year") or ""),
                    "source":   "Semantic Scholar",
                    "url":      f"https://www.semanticscholar.org/paper/{p.get('paperId','')}",
                    "doi":      eids.get("DOI", ""),
                    "ieee_id":  eids.get("DBLP", ""),
                    "venue":    p.get("venue", ""),
                    "citations": p.get("citationCount", 0),
                    "pdf_url":  (p.get("openAccessPdf") or {}).get("url", ""),
                })
    except Exception as e:
        logger.warning(f"Semantic Scholar fetch failed: {e}")
    return papers


# ── CrossRef fetcher (journals, IEEE, ACM, Springer) ─────────────────────────
async def fetch_crossref(query: str, rows: int = 20) -> list[dict]:
    params = {
        "query":  query,
        "rows":   rows,
        "sort":   "published",
        "order":  "desc",
        "select": "title,abstract,author,published,container-title,DOI,URL,publisher",
    }
    papers = []
    try:
        async with httpx.AsyncClient(timeout=15, headers=HEADERS) as client:
            r = await client.get(CROSSREF_API, params=params)
            r.raise_for_status()
            items = r.json().get("message", {}).get("items", [])
            for p in items:
                # CrossRef title is a list
                title = " ".join(p.get("title", [])) or ""
                abstract = p.get("abstract", "").replace("<jats:p>","").replace("</jats:p>","")
                authors = [
                    f"{a.get('given','')} {a.get('family','')}".strip()
                    for a in (p.get("author") or [])[:5]
                ]
                pub = p.get("published", {}).get("date-parts", [[""]])[0]
                year = str(pub[0]) if pub else ""
                venue = " ".join(p.get("container-title", [])) or p.get("publisher","")
                papers.append({
                    "title":   title,
                    "abstract": abstract,
                    "authors": authors,
                    "year":    year,
                    "source":  "CrossRef",
                    "url":     p.get("URL",""),
                    "doi":     p.get("DOI",""),
                    "venue":   venue,
                })
    except Exception as e:
        logger.warning(f"CrossRef fetch failed: {e}")
    return papers


# ── PubMed fetcher ────────────────────────────────────────────────────────────
async def fetch_pubmed(query: str, retmax: int = 15) -> list[dict]:
    papers = []
    try:
        async with httpx.AsyncClient(timeout=15, headers=HEADERS) as client:
            # Search
            search_params = {
                "db":      "pubmed",
                "term":    query,
                "retmax":  retmax,
                "retmode": "json",
                "sort":    "pub+date",
            }
            r = await client.get(PUBMED_SEARCH, params=search_params)
            r.raise_for_status()
            ids = r.json().get("esearchresult", {}).get("idlist", [])
            if not ids:
                return []
            # Fetch summaries
            fetch_params = {
                "db":      "pubmed",
                "id":      ",".join(ids),
                "retmode": "json",
            }
            r2 = await client.get(PUBMED_FETCH, params=fetch_params)
            r2.raise_for_status()
            result = r2.json().get("result", {})
            for uid in ids:
                p = result.get(uid, {})
                if not p:
                    continue
                authors = [a.get("name","") for a in (p.get("authors") or [])[:5]]
                papers.append({
                    "title":   p.get("title",""),
                    "abstract": "",
                    "authors": authors,
                    "year":    p.get("pubdate","")[:4],
                    "source":  "PubMed",
                    "url":     f"https://pubmed.ncbi.nlm.nih.gov/{uid}/",
                    "venue":   p.get("fulljournalname",""),
                })
    except Exception as e:
        logger.warning(f"PubMed fetch failed: {e}")
    return papers


# ── CORE (open access) fetcher ────────────────────────────────────────────────
async def fetch_core(query: str, limit: int = 15, api_key: str = "") -> list[dict]:
    papers = []
    try:
        headers = {**HEADERS}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        params = {"q": query, "limit": limit}
        async with httpx.AsyncClient(timeout=15, headers=headers) as client:
            r = await client.get(CORE_API, params=params)
            r.raise_for_status()
            for p in r.json().get("results", []):
                papers.append({
                    "title":    p.get("title",""),
                    "abstract": p.get("abstract",""),
                    "authors":  [a.get("name","") for a in (p.get("authors") or [])[:5]],
                    "year":     str(p.get("yearPublished",""))[:4],
                    "source":   "CORE (Open Access)",
                    "url":      p.get("downloadUrl","") or p.get("sourceFulltextUrls",[""])[0],
                    "venue":    p.get("publisher",""),
                    "doi":      p.get("doi",""),
                })
    except Exception as e:
        logger.warning(f"CORE fetch failed: {e}")
    return papers


# ── Master fetch function ─────────────────────────────────────────────────────
async def fetch_papers_from_all_sources(
    query: str,
    max_total: int = 100,
    sources: list[str] | None = None,
    core_api_key: str = "",
) -> list[dict]:
    """
    Fetch papers from ALL sources in parallel.
    Sources: arxiv, semantic_scholar, crossref, pubmed, core
    Returns deduplicated list sorted by year desc.
    """
    if sources is None:
        sources = ["arxiv", "semantic_scholar", "crossref", "pubmed", "core"]

    per_source = max(10, max_total // len(sources))

    tasks = []
    if "arxiv"            in sources: tasks.append(fetch_arxiv(query, per_source))
    if "semantic_scholar" in sources: tasks.append(fetch_semantic_scholar(query, per_source))
    if "crossref"         in sources: tasks.append(fetch_crossref(query, per_source))
    if "pubmed"           in sources: tasks.append(fetch_pubmed(query, per_source))
    if "core"             in sources: tasks.append(fetch_core(query, per_source, core_api_key))

    results = await asyncio.gather(*tasks, return_exceptions=True)

    all_papers = []
    for r in results:
        if isinstance(r, list):
            all_papers.extend(r)
        elif isinstance(r, Exception):
            logger.warning(f"Source fetch error: {r}")

    # Deduplicate by title (normalized)
    seen = set()
    unique = []
    for p in all_papers:
        key = re.sub(r"[^a-z0-9]", "", (p.get("title") or "").lower())[:60]
        if key and key not in seen:
            seen.add(key)
            unique.append(p)

    # Sort by year desc
    def year_key(p):
        try:
            return int(p.get("year","0")[:4] or "0")
        except Exception:
            return 0

    unique.sort(key=year_key, reverse=True)

    logger.info(f"Fetched {len(unique)} unique papers for query='{query}'")
    return unique[:max_total]
