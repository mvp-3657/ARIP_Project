from pydantic_settings import BaseSettings, SettingsConfigDict
from functools import lru_cache


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # ── Application ────────────────────────────────────────────
    app_env: str = "development"
    secret_key: str = "change-me-in-production"
    app_title: str = "ARIP - Autonomous Research Intelligence Platform"
    app_version: str = "1.0.0"

    # ── PostgreSQL ─────────────────────────────────────────────
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_db: str = "arip"
    postgres_user: str = "arip_user"
    postgres_password: str = "arip_secret"
    database_url: str = "postgresql+asyncpg://arip_user:arip_secret@localhost:5432/arip"

    # ── Neo4j ──────────────────────────────────────────────────
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "arip_neo4j_secret"

    # ── Redis ──────────────────────────────────────────────────
    redis_host: str = "localhost"
    redis_port: int = 6379
    redis_password: str = "arip_redis_secret"

    # ── ChromaDB ───────────────────────────────────────────────
    chroma_host: str = "localhost"
    chroma_port: int = 8001
    chroma_auth_token: str = "arip_chroma_token"
    chroma_collection_name: str = "arip_papers"

    # ── LLM ────────────────────────────────────────────────────
    openai_api_key: str = ""
    gemini_api_key: str = ""
    ollama_base_url: str = "http://localhost:11434"
    default_llm_provider: str = "gemini"

    # ── ML Models ──────────────────────────────────────────────
    scibert_model: str = "allenai/scibert_scivocab_uncased"
    deberta_model: str = "microsoft/deberta-v3-base"
    sentence_transformer: str = "sentence-transformers/all-MiniLM-L6-v2"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    hf_cache_dir: str = "./ml/model_cache"

    # ── Upload ─────────────────────────────────────────────────
    upload_dir: str = "./data/uploads"
    max_upload_size_mb: int = 50


@lru_cache()
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
