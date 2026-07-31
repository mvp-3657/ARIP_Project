"""
Shim for optional Neo4j client.
Returns a NullClient if the neo4j package is not installed.
"""


class _NullNeo4jClient:
    _driver = None

    async def connect(self): pass
    async def close(self): pass
    async def execute_query(self, *a, **kw): return []
    async def execute_write(self, *a, **kw): pass
    async def get_graph_data(self, *a, **kw): return {"nodes": [], "edges": [], "stats": {}}
    async def create_paper_node(self, *a, **kw): return None
    async def create_entity_node(self, *a, **kw): return None
    async def create_relationship(self, *a, **kw): return None
    async def find_research_gaps(self, *a, **kw): return []
    async def get_node_neighbors(self, *a, **kw): return []


try:
    from neo4j import AsyncGraphDatabase, AsyncDriver  # noqa: F401

    class Neo4jClient:
        def __init__(self):
            self._driver: AsyncDriver | None = None

        async def connect(self):
            from app.core.config import settings
            self._driver = AsyncGraphDatabase.driver(
                settings.neo4j_uri,
                auth=(settings.neo4j_user, settings.neo4j_password),
            )

        async def close(self):
            if self._driver:
                await self._driver.close()

        async def execute_query(self, query: str, params: dict = {}) -> list:
            if not self._driver:
                return []
            async with self._driver.session() as s:
                result = await s.run(query, params)
                return [dict(r) async for r in result]

        async def execute_write(self, query: str, params: dict = {}):
            if not self._driver:
                return
            async with self._driver.session() as s:
                await s.run(query, params)

        async def get_graph_data(self, domain_filter=None) -> dict:
            where = f"WHERE n.domain = '{domain_filter}'" if domain_filter else ""
            nodes = await self.execute_query(
                f"MATCH (n) {where} RETURN n LIMIT 200"
            )
            edges = await self.execute_query(
                f"MATCH (a)-[r]->(b) {where} RETURN a.id as source, b.id as target, type(r) as label LIMIT 500"
            )
            return {"nodes": nodes, "edges": edges, "stats": {}}

        async def create_paper_node(self, paper_data: dict):
            await self.execute_write(
                "MERGE (p:Paper {id: $id}) SET p += $props",
                {"id": str(paper_data.get("id")), "props": paper_data},
            )

        async def create_entity_node(self, entity_type: str, name: str, properties: dict = {}):
            await self.execute_write(
                f"MERGE (e:{entity_type} {{name: $name}}) SET e += $props",
                {"name": name, "props": properties},
            )

        async def create_relationship(self, from_id: str, to_id: str, rel_type: str, properties: dict = {}):
            await self.execute_write(
                f"MATCH (a {{id: $from_id}}), (b {{id: $to_id}}) MERGE (a)-[r:{rel_type}]->(b)",
                {"from_id": from_id, "to_id": to_id},
            )

        async def find_research_gaps(self, domain: str, limit: int = 20) -> list:
            return await self.execute_query(
                """
                MATCH (m:Method) MATCH (d:Dataset)
                WHERE NOT EXISTS { MATCH (m)-[:EVALUATES_ON|APPLIED_TO]->(d) }
                RETURN m.name AS method, d.name AS dataset LIMIT $limit
                """,
                {"limit": limit},
            )

        async def get_node_neighbors(self, node_id: str, depth: int = 2) -> list:
            return await self.execute_query(
                "MATCH (n {id: $id})-[*1..$depth]-(m) RETURN m",
                {"id": node_id, "depth": depth},
            )

    neo4j_client = Neo4jClient()

except ImportError:
    Neo4jClient = _NullNeo4jClient  # type: ignore — class alias for imports
    neo4j_client = _NullNeo4jClient()  # type: ignore
