import httpx
import json
from loguru import logger
from rank_bm25 import BM25Okapi
from app.core.config import settings
from app.core.chroma_client import ChromaClient
from app.core.neo4j_client import Neo4jClient
from app.models.schemas import RAGResult, RAGResponse
from typing import Optional


class RAGService:
    def __init__(self):
        self._sentence_model = None
        self._reranker = None
        self._nli_model = None

    def _get_sentence_model(self):
        if self._sentence_model is None:
            from sentence_transformers import SentenceTransformer
            self._sentence_model = SentenceTransformer(
                settings.sentence_transformer,
                cache_folder=settings.hf_cache_dir,
            )
        return self._sentence_model

    def embed_text(self, text: str) -> list[float]:
        model = self._get_sentence_model()
        return model.encode(text, normalize_embeddings=True).tolist()

    def reciprocal_rank_fusion(
        self, ranked_lists: list[list[dict]], k: int = 60
    ) -> list[dict]:
        """Merge multiple ranked lists using RRF."""
        scores: dict[str, float] = {}
        items: dict[str, dict] = {}
        for ranked in ranked_lists:
            for rank, item in enumerate(ranked):
                doc_id = item.get("id", str(rank))
                scores[doc_id] = scores.get(doc_id, 0) + 1.0 / (k + rank + 1)
                items[doc_id] = item
        sorted_ids = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)
        return [
            {**items[doc_id], "rrf_score": scores[doc_id]}
            for doc_id in sorted_ids
        ]

    def detect_contradiction(self, query: str, document: str) -> bool:
        """Simple heuristic contradiction detection via negation keywords."""
        contradiction_markers = [
            "however", "contrary to", "in contrast", "disagree",
            "does not", "failed to", "underperforms", "worse than",
            "outperformed by", "cannot", "unable to", "refutes",
        ]
        doc_lower = document.lower()
        return any(marker in doc_lower for marker in contradiction_markers)

    async def hybrid_retrieve(
        self,
        query: str,
        chroma_client: ChromaClient,
        neo4j_client: Neo4jClient,
        n_results: int = 10,
        domain: Optional[str] = None,
    ) -> RAGResponse:
        query_embedding = self.embed_text(query)

        # ── 1. Semantic Search (ChromaDB) ───────────────────────
        where_filter = {"domain": domain} if domain else None
        semantic_results = chroma_client.hybrid_search(
            query, query_embedding, n_results
        )

        # ── 2. Graph Search (Neo4j) ─────────────────────────────
        graph_nodes = await neo4j_client.search_nodes(query, limit=n_results)
        graph_results = [
            {
                "id": f"graph_{n.get('id', i)}",
                "text": f"{n.get('name', '')} — {n.get('description', '')}",
                "metadata": {"type": n.get("type", ""), "source": "neo4j"},
                "score": 0.6,
                "source": "graph",
            }
            for i, n in enumerate(graph_nodes)
        ]

        # ── 3. RRF Fusion ───────────────────────────────────────
        fused = self.reciprocal_rank_fusion([semantic_results, graph_results])

        # ── 4. Contradiction Detection ──────────────────────────
        supporting = []
        contradicting = []
        for item in fused[:n_results]:
            text = item.get("text", "")
            is_contradiction = self.detect_contradiction(query, text)
            rag_result = RAGResult(
                id=item.get("id", ""),
                text=text[:500],
                metadata=item.get("metadata", {}),
                score=item.get("rrf_score", item.get("score", 0.0)),
                source=item.get("source", "semantic"),
                is_contradiction=is_contradiction,
            )
            if is_contradiction:
                contradicting.append(rag_result)
            else:
                supporting.append(rag_result)

        return RAGResponse(
            query=query,
            supporting=supporting[:8],
            contradicting=contradicting[:4],
            total_retrieved=len(fused),
        )

    async def call_llm(
        self, prompt: str, provider: Optional[str] = None,
        system_prompt: str = "You are an expert scientific research assistant."
    ) -> str:
        provider = provider or settings.default_llm_provider
        try:
            if provider == "gemini" and settings.gemini_api_key:
                return await self._call_gemini(prompt, system_prompt)
            elif provider == "openai" and settings.openai_api_key:
                return await self._call_openai(prompt, system_prompt)
            elif provider == "ollama":
                return await self._call_ollama(prompt, system_prompt)
            else:
                return self._fallback_response(prompt)
        except Exception as e:
            logger.error(f"LLM call failed ({provider}): {e}")
            return self._fallback_response(prompt)

    async def _call_gemini(self, prompt: str, system_prompt: str) -> str:
        import google.generativeai as genai
        genai.configure(api_key=settings.gemini_api_key)
        model = genai.GenerativeModel(
            model_name="gemini-1.5-flash",
            system_instruction=system_prompt,
        )
        response = model.generate_content(prompt)
        return response.text

    async def _call_openai(self, prompt: str, system_prompt: str) -> str:
        from openai import AsyncOpenAI
        client = AsyncOpenAI(api_key=settings.openai_api_key)
        response = await client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            max_tokens=2000,
        )
        return response.choices[0].message.content

    async def _call_ollama(self, prompt: str, system_prompt: str) -> str:
        async with httpx.AsyncClient(timeout=120) as client:
            response = await client.post(
                f"{settings.ollama_base_url}/api/generate",
                json={"model": "llama3", "prompt": f"{system_prompt}\n\n{prompt}", "stream": False},
            )
            return response.json().get("response", "")

    def _fallback_response(self, prompt: str) -> str:
        return (
            "⚠️ No LLM API configured. Please set OPENAI_API_KEY, GEMINI_API_KEY, "
            "or ensure Ollama is running. Configure DEFAULT_LLM_PROVIDER in .env."
        )

    async def generate_with_context(
        self, prompt: str, rag_response: RAGResponse, provider: Optional[str] = None
    ) -> str:
        context_parts = [f"[{r.source.upper()}] {r.text}" for r in rag_response.supporting[:5]]
        context = "\n\n".join(context_parts)
        full_prompt = (
            f"Use the following retrieved scientific context to answer the question:\n\n"
            f"CONTEXT:\n{context}\n\n"
            f"QUESTION/TASK:\n{prompt}\n\n"
            f"Provide a thorough, evidence-grounded scientific response."
        )
        return await self.call_llm(full_prompt, provider)


rag_service = RAGService()
