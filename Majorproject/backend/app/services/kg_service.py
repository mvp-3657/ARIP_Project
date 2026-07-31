from loguru import logger
from app.core.neo4j_client import Neo4jClient

# Node type → color mapping for frontend visualization
NODE_COLORS = {
    "Paper": "#3b82f6",       # blue
    "Method": "#8b5cf6",      # violet
    "Dataset": "#10b981",     # emerald
    "Metric": "#f59e0b",      # amber
    "Limitation": "#ef4444",  # red
    "Author": "#06b6d4",      # cyan
    "Domain": "#f97316",      # orange
    "Concept": "#a78bfa",     # light violet
}

NODE_SIZES = {
    "Paper": 18,
    "Method": 14,
    "Dataset": 14,
    "Metric": 10,
    "Limitation": 10,
    "Author": 8,
    "Domain": 20,
    "Concept": 10,
}


class KGService:
    async def build_from_paper(
        self,
        paper_id: str,
        paper_meta: dict,
        entities: list[dict],
        relations: list[dict],
        neo4j_client: Neo4jClient,
    ) -> str:
        """Populate Neo4j from extracted entities/relations. Returns neo4j_node_id."""
        # Create Paper node
        neo4j_id = await neo4j_client.create_paper_node({
            "id": paper_id,
            "title": paper_meta.get("title", "Untitled"),
            "year": paper_meta.get("year"),
            "domain": paper_meta.get("domain", ""),
            "abstract": (paper_meta.get("abstract") or "")[:500],
            "authors": [a.get("name", "") for a in paper_meta.get("authors", [])],
        })

        # Create entity nodes and link to paper
        for ent in entities:
            etype = ent.get("entity_type", "Concept")
            ename = ent.get("entity_name", "")
            if not ename:
                continue
            await neo4j_client.create_entity_node(etype, ename, {
                "confidence": ent.get("confidence", 1.0),
                "context": (ent.get("context") or "")[:200],
            })
            # Link paper → entity
            await neo4j_client.execute_write(
                f"""
                MATCH (p:Paper {{id: $paper_id}})
                MATCH (e:{etype} {{name: $name}})
                MERGE (p)-[:HAS_{etype.upper()}]->(e)
                """,
                {"paper_id": paper_id, "name": ename},
            )
            # Link entity to domain
            if paper_meta.get("domain"):
                await neo4j_client.execute_write(
                    f"""
                    MATCH (e:{etype} {{name: $name}})
                    MERGE (d:Domain {{name: $domain}})
                    MERGE (e)-[:BELONGS_TO]->(d)
                    """,
                    {"name": ename, "domain": paper_meta["domain"]},
                )

        # Create relations between entities
        for rel in relations:
            head = rel.get("head_name", "")
            tail = rel.get("tail_name", "")
            head_type = rel.get("head_type", "Method")
            tail_type = rel.get("tail_type", "Dataset")
            rel_type = rel.get("relation_type", "RELATED_TO")
            if head and tail:
                await neo4j_client.create_relationship(
                    head, head_type, tail, tail_type, rel_type,
                    {"confidence": rel.get("confidence", 1.0)},
                )

        logger.info(f"✅ KG built for paper {paper_id}: {len(entities)} entities, {len(relations)} relations")
        return neo4j_id

    async def get_visualization_data(
        self, neo4j_client: Neo4jClient, domain_filter: str | None = None
    ) -> dict:
        """Return enriched graph data for Sigma.js."""
        raw = await neo4j_client.get_graph_data(domain_filter)
        nodes = []
        for n in raw.get("nodes", []):
            label = n.get("label", "Concept")
            nodes.append({
                "id": str(n["id"]),
                "label": n.get("name", ""),
                "type": label,
                "description": n.get("description", ""),
                "color": NODE_COLORS.get(label, "#64748b"),
                "size": NODE_SIZES.get(label, 10),
            })
        edges = []
        for e in raw.get("edges", []):
            edges.append({
                "id": str(e["id"]),
                "source": str(e["source"]),
                "target": str(e["target"]),
                "label": e.get("label", ""),
            })
        return {"nodes": nodes, "edges": edges}

    async def get_stats(self, neo4j_client: Neo4jClient) -> dict:
        return await neo4j_client.get_graph_stats()


kg_service = KGService()
