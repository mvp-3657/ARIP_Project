"""
ArXiv Service — fetches latest real research papers for any domain.
Uses the free arXiv API (no key needed).
"""
import httpx, asyncio, re
from xml.etree import ElementTree as ET
from loguru import logger

ARXIV_API = "https://export.arxiv.org/api/query"
NS = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}

# Domain → arXiv category + search terms
DOMAIN_MAP = {
    "NLP":                 ("cs.CL", "natural language processing"),
    "LLMs":                ("cs.CL", "large language models transformer"),
    "Computer Vision":     ("cs.CV", "computer vision image recognition"),
    "Generative AI":       ("cs.LG", "generative AI diffusion model GAN"),
    "Healthcare AI":       ("cs.LG", "medical AI healthcare deep learning"),
    "Cybersecurity":       ("cs.CR", "cybersecurity intrusion detection adversarial"),
    "Robotics":            ("cs.RO", "robot learning autonomous navigation"),
    "Edge AI":             ("cs.LG", "edge computing federated learning IoT"),
    "Autonomous Systems":  ("cs.AI", "autonomous driving reinforcement learning"),
    "Data Science":        ("cs.LG", "machine learning data mining feature engineering"),
    "Federated Learning":  ("cs.LG", "federated learning privacy distributed"),
    "Explainable AI":      ("cs.AI", "explainability interpretability XAI SHAP LIME"),
    "Graph Neural Networks":("cs.LG","graph neural network GNN knowledge graph"),
    "Reinforcement Learning":("cs.LG","reinforcement learning reward policy optimization"),
    "Multimodal AI":       ("cs.CV", "multimodal vision language model CLIP"),
    "Time Series":         ("cs.LG", "time series forecasting temporal anomaly"),
    "Drug Discovery":      ("q-bio.BM","drug discovery molecule protein AI"),
    "Climate AI":          ("cs.LG", "climate change prediction environmental AI"),
}

def _domain_query(domain: str):
    """Return (category, search_terms) for a domain."""
    for key, val in DOMAIN_MAP.items():
        if key.lower() in domain.lower() or domain.lower() in key.lower():
            return val
    # fallback — treat full domain as search term
    clean = re.sub(r"[^a-zA-Z0-9 ]", "", domain)
    return ("cs.AI", clean or domain)


async def fetch_papers(domain: str, max_results: int = 20) -> list[dict]:
    """Fetch the latest arXiv papers for a domain. Returns list of paper dicts."""
    cat, terms = _domain_query(domain)
    query = f"cat:{cat} AND ti:{terms.split()[0]}"
    params = {
        "search_query": query,
        "start": 0,
        "max_results": max_results,
        "sortBy": "submittedDate",
        "sortOrder": "descending",
    }
    try:
        async with httpx.AsyncClient(timeout=15) as client:
            r = await client.get(ARXIV_API, params=params)
            r.raise_for_status()
        return _parse_arxiv_xml(r.text)
    except Exception as e:
        logger.warning(f"ArXiv fetch failed ({e}), trying broader query")
        try:
            params["search_query"] = f"all:{terms}"
            async with httpx.AsyncClient(timeout=15) as client:
                r = await client.get(ARXIV_API, params=params)
            return _parse_arxiv_xml(r.text)
        except Exception as e2:
            logger.error(f"ArXiv fetch failed completely: {e2}")
            return []


def _parse_arxiv_xml(xml_text: str) -> list[dict]:
    root = ET.fromstring(xml_text)
    papers = []
    for entry in root.findall("atom:entry", NS):
        def txt(tag):
            el = entry.find(tag, NS)
            return el.text.strip() if el is not None and el.text else ""

        arxiv_id = txt("atom:id").split("/abs/")[-1]
        title    = re.sub(r"\s+", " ", txt("atom:title"))
        abstract = re.sub(r"\s+", " ", txt("atom:summary"))
        authors  = [a.find("atom:name", NS).text for a in entry.findall("atom:author", NS)
                    if a.find("atom:name", NS) is not None]
        year     = txt("atom:published")[:4]

        # Extract categories
        cats = [c.attrib.get("term","") for c in entry.findall("atom:category", NS)]

        # Heuristic keyword extraction from abstract
        methods   = _extract_methods(abstract)
        datasets  = _extract_datasets(abstract)
        metrics   = _extract_metrics(abstract)
        limitations = _extract_limitations(abstract)
        future    = _extract_future_work(abstract)

        papers.append({
            "arxiv_id":    arxiv_id,
            "title":       title,
            "abstract":    abstract,
            "authors":     authors[:5],
            "year":        year,
            "categories":  cats[:3],
            "url":         f"https://arxiv.org/abs/{arxiv_id}",
            "methods":     methods,
            "datasets":    datasets,
            "metrics":     metrics,
            "limitations": limitations,
            "future_work": future,
        })
    return papers


# ── Keyword extractors ────────────────────────────────────────────────────────
_METHOD_KWS = [
    "transformer","bert","gpt","llm","cnn","rnn","lstm","gnn","graph neural",
    "diffusion","vae","gan","attention","self-attention","cross-attention",
    "contrastive","reinforcement learning","federated","knowledge distillation",
    "fine-tuning","prompt","rag","retrieval","zero-shot","few-shot","in-context",
    "vision-language","multimodal","encoder","decoder","u-net","resnet","vit",
    "yolo","svm","random forest","xgboost","gradient boosting","decision tree",
    "clustering","embedding","tokenizer","normalization","regularization",
    "meta-learning","transfer learning","active learning","semi-supervised",
    "self-supervised","contrastive learning","curriculum learning","data augmentation",
]
_DATASET_KWS = [
    "imagenet","coco","cifar","mnist","glue","squad","ms-coco","pascal",
    "celeba","lfw","voc","ade20k","cityscapes","kitti","waymo","nuscenes",
    "pubmed","mimic","chexpert","nihchest","covid","arxiv","common crawl",
    "cc3m","laion","wikipedia","bookscorpus","openwebtext","pile",
    "commonsense qa","hellaswag","winogrande","mmlu","truthfulqa","gsm8k",
    "humaneval","mbpp","code contests","leetcode","kaggle",
]
_METRIC_KWS = [
    "accuracy","f1","precision","recall","auc","roc","bleu","rouge","meteor",
    "perplexity","throughput","latency","fps","top-1","top-5","map","iou",
    "dice","ssim","fid","inception score","clip score","human eval",
    "win rate","pass@k","exact match","cer","wer","ndcg","mrr",
]
_LIMIT_PATTERNS = [
    r"(?:however|limitation|drawback|challenge|issue|problem|bottleneck|constraint)[s]?[,:]?\s+([^.]{10,120})",
    r"(?:fail|struggle|unable|cannot|do not|does not)\s+(?:to\s+)?([^.]{10,100})",
    r"(?:lack(?:s|ing)?|insufficient|limited)\s+([^.]{10,100})",
    r"(?:open problem|open question|unsolved|unexplored)[s]?[,:]?\s*([^.]{10,100})",
]
_FUTURE_PATTERNS = [
    r"future\s+(?:work|research|direction|study)[s]?[,:]?\s*([^.]{10,120})",
    r"(?:plan|intend|aim|hope)\s+to\s+([^.]{10,100})",
    r"(?:could|should|may|might)\s+(?:be\s+)?(?:extended|improved|applied)[^.]{0,80}",
    r"(?:promising|potential)\s+(?:direction|avenue|application)[s]?[,:]?\s*([^.]{10,100})",
]


def _extract_methods(text: str) -> list[str]:
    tl = text.lower()
    return list({kw for kw in _METHOD_KWS if kw in tl})[:6]


def _extract_datasets(text: str) -> list[str]:
    tl = text.lower()
    return list({kw.upper() if len(kw)<=6 else kw.title() for kw in _DATASET_KWS if kw in tl})[:4]


def _extract_metrics(text: str) -> list[str]:
    tl = text.lower()
    return list({kw.upper() if len(kw)<=5 else kw for kw in _METRIC_KWS if kw in tl})[:5]


def _extract_limitations(text: str) -> list[str]:
    found = []
    for pat in _LIMIT_PATTERNS:
        for m in re.finditer(pat, text, re.IGNORECASE):
            s = m.group(1).strip().rstrip(".,;")
            if 15 < len(s) < 150:
                found.append(s)
    return found[:3]


def _extract_future_work(text: str) -> list[str]:
    found = []
    for pat in _FUTURE_PATTERNS:
        for m in re.finditer(pat, text, re.IGNORECASE):
            try:
                s = m.group(1).strip().rstrip(".,;")
            except IndexError:
                s = m.group(0).strip().rstrip(".,;")
            if 15 < len(s) < 150:
                found.append(s)
    return found[:3]
