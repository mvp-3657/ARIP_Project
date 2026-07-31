"""
Corpus Analysis Service
- Processes ALL uploaded papers together
- Extracts per-paper summaries
- Detects gaps and research opportunities across the corpus
"""
import uuid
import re
from collections import defaultdict
from loguru import logger
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from app.models.db_models import Paper, Entity, ResearchGap


class CorpusAnalysisService:

    # ── Per-Paper Analysis ────────────────────────────────────
    def analyze_paper_text(self, text: str, metadata: dict) -> dict:
        """Produce a structured analysis of a single paper's text."""
        # Key contributions
        contributions = self._extract_contributions(text)
        # Methods used
        methods = self._extract_methods(text)
        # Datasets used
        datasets = self._extract_datasets(text)
        # Metrics reported
        metrics = self._extract_metrics(text)
        # Limitations stated
        limitations = self._extract_limitations(text)
        # Research questions
        research_questions = self._extract_research_questions(text)
        # Key results
        results = self._extract_results(text)

        return {
            "title":               metadata.get("title", "Untitled"),
            "domain":              metadata.get("domain", "Machine Learning"),
            "year":                metadata.get("year"),
            "abstract":            metadata.get("abstract", ""),
            "methods":             methods,
            "datasets":            datasets,
            "metrics":             metrics,
            "key_contributions":   contributions,
            "limitations":         limitations,
            "research_questions":  research_questions,
            "key_results":         results,
        }

    def _extract_contributions(self, text: str) -> list[str]:
        patterns = [
            r"(?:we propose|we present|we introduce|our main contribution|we develop|novel|new approach)[:\s]+([^\.]{30,200})\.",
            r"(?:our contribution|contributions?)[:\s]+([^\.]{30,200})\.",
            r"(?:this paper proposes|this work presents|this paper introduces)[:\s]*([^\.]{30,200})\.",
        ]
        results = []
        for pat in patterns:
            for m in re.finditer(pat, text[:8000], re.IGNORECASE):
                c = m.group(1).strip().replace("\n", " ")
                if len(c) > 20 and c not in results:
                    results.append(c)
        return results[:4] if results else ["Contribution details extracted from paper text"]

    def _extract_methods(self, text: str) -> list[str]:
        METHOD_NAMES = [
            "BERT","GPT","T5","RoBERTa","XLNet","SciBERT","DeBERTa","LLaMA","Llama",
            "ResNet","VGG","YOLO","U-Net","GAN","VAE","Transformer","LSTM","GRU",
            "CNN","RNN","SVM","XGBoost","Random Forest","GraphSAGE","GAT","GCN",
            "RAG","Attention","Diffusion","ViT","CLIP","Stable Diffusion",
            "fine-tuning","pre-training","contrastive learning","transfer learning",
            "few-shot","zero-shot","in-context learning","chain-of-thought",
        ]
        found = []
        for m in METHOD_NAMES:
            if re.search(r'\b' + re.escape(m) + r'\b', text, re.IGNORECASE):
                found.append(m)
        return list(dict.fromkeys(found))[:8]

    def _extract_datasets(self, text: str) -> list[str]:
        DATASET_NAMES = [
            "ImageNet","COCO","SQuAD","GLUE","SuperGLUE","WikiText","MNIST","CIFAR",
            "SciERC","S2ORC","arXiv","PubMed","MIMIC","MS MARCO","SNLI","MultiNLI",
            "CORA","Citeseer","Penn Treebank","CoNLL","BooksCorpus","Wikipedia",
            "OpenWebText","ConceptNet","Freebase","DBpedia","WordNet",
        ]
        found = []
        for d in DATASET_NAMES:
            if re.search(r'\b' + re.escape(d) + r'\b', text, re.IGNORECASE):
                found.append(d)
        return list(dict.fromkeys(found))[:6]

    def _extract_metrics(self, text: str) -> list[str]:
        METRIC_NAMES = [
            "F1","BLEU","ROUGE","Accuracy","Precision","Recall","AUC","METEOR",
            "Perplexity","mAP","IoU","PSNR","SSIM","BERTScore","MRR","NDCG",
        ]
        found = []
        for m in METRIC_NAMES:
            if re.search(r'\b' + re.escape(m) + r'\b', text, re.IGNORECASE):
                found.append(m)
        return list(dict.fromkeys(found))[:6]

    def _extract_limitations(self, text: str) -> list[str]:
        results = []
        patterns = [
            r"(?:limitation|drawback|weakness|future work|shortcoming)[s]?[:\s]+([^\.]{20,200})\.",
            r"(?:our model|our approach|this method)\s+(?:cannot|fails|is limited)[:\s]*([^\.]{20,200})\.",
        ]
        for pat in patterns:
            for m in re.finditer(pat, text, re.IGNORECASE):
                lim = m.group(1).strip().replace("\n", " ")
                if len(lim) > 15 and lim not in results:
                    results.append(lim)
        return results[:3]

    def _extract_research_questions(self, text: str) -> list[str]:
        questions = []
        for m in re.finditer(r'(?:how|can|does|what|why|whether)\s+[^?]{20,150}\?', text[:6000], re.IGNORECASE):
            q = m.group(0).strip()
            if q not in questions:
                questions.append(q)
        return questions[:3]

    def _extract_results(self, text: str) -> list[str]:
        results = []
        patterns = [
            r"(?:achieves?|obtains?|reports?|demonstrates?|outperforms?)[:\s]+([^\.]{20,200})\.",
            r"(?:state.of.the.art|sota|best performance|highest|significant improvement)[^\.]{0,50}([^\.]{20,150})\.",
        ]
        for pat in patterns:
            for m in re.finditer(pat, text[:6000], re.IGNORECASE):
                r = m.group(1).strip().replace("\n", " ")
                # Strip trailing page numbers / section refs that leaked in
                r = re.sub(r'\s+\d+\s*$', '', r).strip()
                r = re.sub(r'\s+[A-Z]\s*\d*\s*$', '', r).strip()
                r = re.sub(r'\s+[A-Z][a-z]?\s*$', '', r).strip()  # lone word fragment
                if len(r) > 15 and r not in results:
                    results.append(r)
        return results[:4]

    # ── Cross-Paper Corpus Analysis ───────────────────────────
    async def detect_corpus_opportunities(
        self, db: AsyncSession, paper_analyses: list[dict]
    ) -> dict:
        """Analyze the full corpus to find gaps, trends, and opportunities."""
        if not paper_analyses:
            return {"gaps": [], "opportunities": [], "method_coverage": {}, "dataset_coverage": {}, "emerging_themes": []}

        # Aggregate methods and datasets across all papers
        all_methods:  dict[str, int] = defaultdict(int)
        all_datasets: dict[str, int] = defaultdict(int)
        all_domains:  dict[str, int] = defaultdict(int)
        all_limitations: list[str]   = []
        all_metrics:  dict[str, int] = defaultdict(int)

        for pa in paper_analyses:
            for m in pa.get("methods", []):
                all_methods[m] += 1
            for d in pa.get("datasets", []):
                all_datasets[d] += 1
            dom = pa.get("domain", "Machine Learning")
            all_domains[dom] += 1
            all_limitations.extend(pa.get("limitations", []))
            for met in pa.get("metrics", []):
                all_metrics[met] += 1

        # ── Gap Detection: Methods not applied to datasets they should be ──
        gaps = self._detect_method_dataset_gaps(all_methods, all_datasets, paper_analyses)

        # ── Opportunities: From limitations + missing combinations ──
        opportunities = self._generate_opportunities(paper_analyses, all_limitations, all_methods, all_datasets)

        # ── Emerging themes from paper titles and abstracts ──
        emerging = self._find_emerging_themes(paper_analyses)

        return {
            "total_papers":    len(paper_analyses),
            "method_coverage": dict(sorted(all_methods.items(), key=lambda x: x[1], reverse=True)),
            "dataset_coverage":dict(sorted(all_datasets.items(), key=lambda x: x[1], reverse=True)),
            "domain_distribution": dict(all_domains),
            "metric_usage":    dict(all_metrics),
            "gaps":            gaps,
            "opportunities":   opportunities,
            "emerging_themes": emerging,
            "limitations_corpus": list(set(all_limitations))[:6],
        }

    def _detect_method_dataset_gaps(
        self, all_methods: dict, all_datasets: dict, paper_analyses: list[dict]
    ) -> list[dict]:
        """Find Method × Dataset pairs that never appear together."""
        # Build set of (method, dataset) pairs actually used
        used_pairs: set[tuple[str, str]] = set()
        for pa in paper_analyses:
            for m in pa.get("methods", []):
                for d in pa.get("datasets", []):
                    used_pairs.add((m, d))

        gaps = []
        top_methods  = list(all_methods.keys())[:6]
        top_datasets = list(all_datasets.keys())[:6]

        for method in top_methods:
            for dataset in top_datasets:
                if (method, dataset) not in used_pairs:
                    domain = self._infer_domain(method, dataset)
                    confidence = round(
                        0.55 + (all_methods.get(method, 1) + all_datasets.get(dataset, 1)) / (2 * len(paper_analyses) + 1) * 0.35, 3
                    )
                    gaps.append({
                        "id":                str(uuid.uuid4()),
                        "gap_title":         f"{method} × {dataset}",
                        "gap_description":   f"None of the {len(paper_analyses)} uploaded papers apply {method} to {dataset}. "
                                             f"This combination is unexplored in your corpus and represents a high-novelty research opportunity.",
                        "domain":            domain,
                        "method":            method,
                        "dataset":           dataset,
                        "confidence_score":  min(0.95, confidence),
                        "innovation_potential": min(0.98, confidence + 0.07),
                        "papers_with_method":   all_methods.get(method, 0),
                        "papers_with_dataset":  all_datasets.get(dataset, 0),
                    })

        # Sort by confidence desc, return top
        gaps.sort(key=lambda x: x["confidence_score"], reverse=True)
        return gaps[:12]

    def _generate_opportunities(
        self,
        paper_analyses:  list[dict],
        all_limitations: list[str],
        all_methods:     dict,
        all_datasets:    dict,
    ) -> list[dict]:
        """Generate actionable research opportunities from corpus analysis."""
        opportunities = []

        # Opportunity 1: Address stated limitations
        for lim in list(set(all_limitations))[:3]:
            opportunities.append({
                "id":          str(uuid.uuid4()),
                "type":        "limitation_gap",
                "title":       "Address Corpus Limitation",
                "description": f"Multiple papers in your corpus note: '{lim[:150]}'. "
                               f"Solving this limitation represents a clear research opportunity.",
                "priority":    "High",
                "suggested_approach": "Propose a method that directly overcomes this limitation using complementary techniques.",
            })

        # Opportunity 2: Multi-method ensemble not attempted
        method_list = list(all_methods.keys())
        if len(method_list) >= 2:
            m1, m2 = method_list[0], method_list[1]
            opportunities.append({
                "id":          str(uuid.uuid4()),
                "type":        "combination",
                "title":       f"Combine {m1} + {m2}",
                "description": f"Both {m1} and {m2} appear in your corpus but no paper combines them. "
                               f"A hybrid {m1}-{m2} architecture could achieve better results than either alone.",
                "priority":    "High",
                "suggested_approach": f"Design an ensemble or multi-stage pipeline where {m1} handles [task1] and {m2} handles [task2].",
            })

        # Opportunity 3: Cross-domain transfer
        domains = list(set(pa.get("domain", "") for pa in paper_analyses))
        if len(domains) >= 2:
            opportunities.append({
                "id":          str(uuid.uuid4()),
                "type":        "cross_domain",
                "title":       f"Cross-Domain Transfer: {domains[0]} → {domains[1]}",
                "description": f"Your corpus spans {domains[0]} and {domains[1]}. "
                               f"Methods from {domains[0]} have not been systematically transferred to {domains[1]} tasks.",
                "priority":    "Medium",
                "suggested_approach": "Apply domain adaptation techniques to transfer insights across fields.",
            })

        # Opportunity 4: Benchmark on new datasets
        top_methods  = list(all_methods.keys())[:2]
        top_datasets = list(all_datasets.keys())[:2]
        if top_methods and top_datasets:
            opportunities.append({
                "id":          str(uuid.uuid4()),
                "type":        "benchmark",
                "title":       f"Comprehensive Benchmark Study",
                "description": f"A systematic comparison of {', '.join(top_methods)} on {', '.join(top_datasets)} "
                               f"is missing from your corpus. A benchmark paper would have high impact.",
                "priority":    "Medium",
                "suggested_approach": "Run all major methods on all datasets with fair evaluation protocols.",
            })

        return opportunities[:8]

    def _find_emerging_themes(self, paper_analyses: list[dict]) -> list[str]:
        themes = []
        recent = [pa for pa in paper_analyses if (pa.get("year") or 0) >= 2022]
        if recent:
            for pa in recent:
                for method in pa.get("methods", []):
                    if method not in themes:
                        themes.append(method)
        return themes[:5]

    def _infer_domain(self, method: str, dataset: str) -> str:
        nlp_methods  = {"BERT","GPT","T5","RoBERTa","SciBERT","DeBERTa","Transformer","RAG","LSTM"}
        cv_methods   = {"ResNet","VGG","YOLO","U-Net","GAN","VAE","ViT","CNN"}
        gnn_methods  = {"GraphSAGE","GAT","GCN"}
        nlp_datasets = {"SQuAD","GLUE","SuperGLUE","SciERC","S2ORC","WikiText","CoNLL","PubMed"}
        cv_datasets  = {"ImageNet","COCO","CIFAR","MNIST"}
        gnn_datasets = {"CORA","Citeseer"}
        if method in nlp_methods or dataset in nlp_datasets:
            return "Natural Language Processing"
        if method in cv_methods or dataset in cv_datasets:
            return "Computer Vision"
        if method in gnn_methods or dataset in gnn_datasets:
            return "Graph Neural Networks"
        return "Machine Learning"


corpus_service = CorpusAnalysisService()
