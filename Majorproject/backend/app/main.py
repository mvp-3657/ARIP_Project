from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

from app.core.config import settings
from app.core.database import init_db
from app.core.neo4j_client import neo4j_client
from app.core.chroma_client import chroma_client
from app.core.redis_client import redis_client
from app.api import corpus

# Dynamically load optional routers (degrade if a dep is missing)
_routers = []
for _mod in ["papers", "graph", "gaps", "novelty", "rag",
             "agents", "hypothesis", "proposal", "review", "trends",
             "ml_evaluation", "domain_research"]:
    try:
        import importlib
        _m = importlib.import_module(f"app.api.{_mod}")
        _routers.append(_m.router)
    except Exception as _e:
        logger.warning(f"Router '{_mod}' skipped: {_e}")

try:
    from app.api.websocket import router as ws_router
except Exception:
    ws_router = None  # type: ignore


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("🚀 ARIP starting up...")
    try:
        await init_db()
        logger.info("✅ Database ready")
    except Exception as e:
        logger.error(f"DB init error: {e}")
    for svc_name, svc in [("Neo4j", neo4j_client), ("ChromaDB", chroma_client), ("Redis", redis_client)]:
        try:
            await svc.connect()
            logger.info(f"✅ {svc_name} connected")
        except Exception as e:
            logger.warning(f"⚠️  {svc_name} unavailable (degraded mode): {e}")
    logger.info("✅ ARIP Backend ready → http://localhost:8000/docs")
    yield
    logger.info("🛑 Shutting down...")
    for svc in [neo4j_client, redis_client]:
        try:
            await svc.close()
        except Exception:
            pass


app = FastAPI(
    title="ARIP — Autonomous Research Intelligence Platform",
    description="Multi-paper analysis · Research gap detection · Opportunity discovery",
    version=settings.app_version,
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Core router (always available) ───────────────────────────────
app.include_router(corpus.router)

# ── Optional routers ─────────────────────────────────────────────
for _router in _routers:
    app.include_router(_router)

if ws_router:
    app.include_router(ws_router)


@app.get("/health", tags=["System"])
async def health():
    return {
        "status": "healthy",
        "version": settings.app_version,
        "services": {
            "neo4j":    getattr(neo4j_client, '_driver', None) is not None,
            "chromadb": getattr(chroma_client, '_client', None) is not None,
            "redis":    getattr(redis_client, '_client', None) is not None,
        },
    }


@app.get("/", tags=["System"])
async def root():
    return {
        "platform": "ARIP — Autonomous Research Intelligence Platform",
        "version":  settings.app_version,
        "docs":     "/docs",
        "primary_endpoints": [
            "POST /corpus/upload  — upload multiple PDFs",
            "GET  /corpus/papers  — list papers with analysis",
            "GET  /corpus/paper/{id} — full paper analysis",
            "GET  /corpus/opportunities — cross-paper gap detection",
        ],
    }
