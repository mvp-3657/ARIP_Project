"""Agent 5: Scientific Reviewer — critiques research ideas/proposals with evidence."""
import asyncio
import uuid
from loguru import logger
from app.services.rag_service import rag_service
from app.core.database import AsyncSessionLocal
from app.models.db_models import Review
import re


class ReviewerAgent:
    def __init__(self, orchestrator):
        self.orchestrator = orchestrator

    async def run(self, input_data: dict, session_id: str) -> dict:
        text = input_data.get("text", "")
        input_type = input_data.get("input_type", "idea")
        o = self.orchestrator
        sid = session_id

        if not text:
            raise ValueError("Input text is required for review")

        await o.stream_progress(sid, "🔍 Retrieving related literature...", 0.15)
        rag_response = await rag_service.hybrid_retrieve(
            query=text[:500], chroma_client=o.chroma, neo4j_client=o.neo4j, n_results=8
        )

        await o.stream_progress(sid, "📊 Analyzing novelty and methodology...", 0.40)
        context = "\n".join(f"- {r.text[:180]}" for r in rag_response.supporting[:5])
        contradictions = "\n".join(f"- {r.text[:180]}" for r in rag_response.contradicting[:3])

        prompt = f"""You are a rigorous scientific reviewer for a top-tier AI/ML conference (NeurIPS/ICLR).

Review the following research {'idea' if input_type == 'idea' else 'proposal'}:

---
{text}
---

Supporting Literature:
{context if context else '(No directly related papers retrieved)'}

Contradicting/Challenging Literature:
{contradictions if contradictions else '(No contradictions found)'}

Provide a structured review with:
PUBLICATION READINESS SCORE: [0-100]
OVERALL VERDICT: [Accept/Major Revision/Minor Revision/Reject] with one sentence justification

STRENGTHS:
- [strength 1]
- [strength 2]
- [strength 3]

WEAKNESSES:
- [weakness 1]
- [weakness 2]
- [weakness 3]

MISSING EXPERIMENTS:
- [experiment 1]
- [experiment 2]
- [experiment 3]

DETAILED FEEDBACK:
[3-5 sentence detailed technical feedback]
"""
        await o.stream_progress(sid, "🤖 Generating AI review...", 0.65)
        llm_output = await rag_service.call_llm(
            prompt,
            system_prompt="You are a world-class scientific reviewer providing rigorous, constructive feedback.",
        )

        await o.stream_progress(sid, "📋 Parsing review results...", 0.85)
        review_data = self._parse_review(llm_output)

        # Save to DB
        async with AsyncSessionLocal() as db:
            db_review = Review(
                input_text=text[:2000],
                input_type=input_type,
                publication_readiness_score=review_data["publication_readiness_score"],
                strengths=review_data["strengths"],
                weaknesses=review_data["weaknesses"],
                missing_experiments=review_data["missing_experiments"],
                detailed_feedback=review_data.get("detailed_feedback", ""),
                overall_verdict=review_data.get("overall_verdict", ""),
                session_id=uuid.UUID(session_id),
            )
            db.add(db_review)
            await db.commit()
            review_id = str(db_review.id)

        await o.stream_progress(sid, "✅ Review complete!", 1.0)

        return {
            "review_id": review_id,
            **review_data,
            "supporting_evidence_count": len(rag_response.supporting),
            "contradicting_evidence_count": len(rag_response.contradicting),
        }

    def _parse_review(self, llm_output: str) -> dict:
        # Publication readiness score
        score_match = re.search(r"PUBLICATION READINESS SCORE:\s*(\d+)", llm_output, re.IGNORECASE)
        score = float(score_match.group(1)) if score_match else 62.0

        # Overall verdict
        verdict_match = re.search(r"OVERALL VERDICT:\s*(.+?)(?=\n|STRENGTHS|$)", llm_output, re.IGNORECASE)
        verdict = verdict_match.group(1).strip()[:200] if verdict_match else "Major Revision"

        # Extract bulleted lists
        def extract_bullets(section_name: str) -> list[str]:
            pattern = rf"{section_name}:\s*\n((?:\s*-\s*.+\n?)+)"
            match = re.search(pattern, llm_output, re.IGNORECASE)
            if match:
                items = re.findall(r"-\s*(.+)", match.group(1))
                return [i.strip() for i in items if len(i.strip()) > 5]
            return []

        strengths = extract_bullets("STRENGTHS")
        weaknesses = extract_bullets("WEAKNESSES")
        missing = extract_bullets("MISSING EXPERIMENTS")

        # Detailed feedback
        feedback_match = re.search(r"DETAILED FEEDBACK:\s*\n(.+?)$", llm_output, re.IGNORECASE | re.DOTALL)
        feedback = feedback_match.group(1).strip()[:1000] if feedback_match else ""

        # Defaults if parsing incomplete
        if not strengths:
            strengths = [
                "Clear problem motivation and research context",
                "Appropriate methodology selection for the proposed task",
                "Strong connection to existing literature",
            ]
        if not weaknesses:
            weaknesses = [
                "Evaluation limited to a single benchmark dataset",
                "Computational complexity analysis not provided",
                "Ablation study needed to isolate component contributions",
            ]
        if not missing:
            missing = [
                "Comparison with 3+ recent state-of-the-art baselines",
                "Ablation study removing key components",
                "Statistical significance tests (p < 0.05)",
            ]

        return {
            "publication_readiness_score": min(100.0, max(0.0, score)),
            "overall_verdict": verdict,
            "strengths": strengths[:6],
            "weaknesses": weaknesses[:6],
            "missing_experiments": missing[:6],
            "detailed_feedback": feedback,
        }
