"""ChromaDB client with NullClient fallback."""


class _NullChromaClient:
    def is_available(self): return False
    async def connect(self): pass
    async def add_documents(self, *a, **kw): pass
    async def query(self, *a, **kw): return {"documents": [], "metadatas": [], "distances": []}
    async def hybrid_search(self, *a, **kw): return []
    async def delete_collection(self): pass
    async def get_collection_stats(self): return {"count": 0}


try:
    import chromadb  # noqa: F401

    class ChromaClient:
        def __init__(self):
            self._client = None
            self._collection = None

        def is_available(self):
            return self._client is not None

        async def connect(self):
            from app.core.config import settings
            import asyncio
            loop = asyncio.get_event_loop()
            self._client = await loop.run_in_executor(
                None,
                lambda: chromadb.HttpClient(host=settings.chroma_host, port=settings.chroma_port),
            )
            self._collection = await loop.run_in_executor(
                None,
                lambda: self._client.get_or_create_collection(settings.chroma_collection_name),
            )

        async def add_documents(self, ids, embeddings, documents, metadatas):
            if not self._collection:
                return
            import asyncio
            await asyncio.get_event_loop().run_in_executor(
                None,
                lambda: self._collection.add(
                    ids=ids, embeddings=embeddings,
                    documents=documents, metadatas=metadatas,
                ),
            )

        async def query(self, query_embedding, n_results=10, where_filter=None):
            if not self._collection:
                return {"documents": [], "metadatas": [], "distances": []}
            import asyncio
            kwargs = {"query_embeddings": [query_embedding], "n_results": n_results}
            if where_filter:
                kwargs["where"] = where_filter
            return await asyncio.get_event_loop().run_in_executor(
                None, lambda: self._collection.query(**kwargs)
            )

        async def hybrid_search(self, query_text, query_embedding, n_results=10):
            return []

        async def delete_collection(self):
            if self._client:
                from app.core.config import settings
                import asyncio
                await asyncio.get_event_loop().run_in_executor(
                    None, lambda: self._client.delete_collection(settings.chroma_collection_name)
                )

        async def get_collection_stats(self):
            if not self._collection:
                return {"count": 0}
            import asyncio
            count = await asyncio.get_event_loop().run_in_executor(
                None, lambda: self._collection.count()
            )
            return {"count": count}

    chroma_client = ChromaClient()

except ImportError:
    ChromaClient = _NullChromaClient  # type: ignore — class alias
    chroma_client = _NullChromaClient()  # type: ignore
