"""Application configuration management."""
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # App
    app_name: str = Field(default="optiRCAgent", description="Application name")
    app_version: str = Field(default="1.0.0", description="Application version")
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = Field(
        default="INFO", description="Logging level"
    )
    debug: bool = Field(default=False, description="Debug mode")

    # Neo4j
    neo4j_uri: str = Field(default="bolt://localhost:7687", description="Neo4j URI")
    neo4j_user: str = Field(default="neo4j", description="Neo4j username")
    neo4j_password: str = Field(default="password", description="Neo4j password")

    # Redis
    redis_host: str = Field(default="localhost", description="Redis host")
    redis_port: int = Field(default=6379, description="Redis port")
    redis_db: int = Field(default=0, description="Redis database")
    redis_password: str | None = Field(default=None, description="Redis password")

    # OpenAI
    openai_api_key: str = Field(default="", description="OpenAI API key")
    openai_model: str = Field(default="gpt-4", description="OpenAI model")
    openai_temperature: float = Field(default=0.0, description="OpenAI temperature")

    # Embedding
    embedding_model: str = Field(
        default="BAAI/bge-large-zh", description="SentenceTransformer model name"
    )
    embedding_device: Literal["cpu", "cuda"] = Field(
        default="cpu", description="Device for embeddings"
    )

    # Session/Cache TTL
    session_ttl_days: int = Field(
        default=7, description="Session cache TTL in days"
    )
    topology_cache_ttl_hours: int = Field(
        default=1, description="Topology cache TTL in hours"
    )

    # LATS Configuration
    max_candidate_nodes: int = Field(
        default=8, description="Maximum candidate nodes for branching"
    )
    causal_chain_max_depth: int = Field(
        default=3, description="Maximum depth for causal chain traversal"
    )
    causal_chain_timeout: int = Field(
        default=5, description="Causal chain skill timeout in seconds"
    )
    case_similarity_threshold: float = Field(
        default=0.75, description="Minimum similarity threshold for case retrieval"
    )
    vector_search_top_k: int = Field(
        default=5, description="Top K results for vector search"
    )

    # API
    api_host: str = Field(default="0.0.0.0", description="API host")
    api_port: int = Field(default=8000, description="API port")
    api_workers: int = Field(default=1, description="Number of API workers")

    @property
    def session_ttl_seconds(self) -> int:
        """Get session TTL in seconds."""
        return self.session_ttl_days * 24 * 60 * 60

    @property
    def topology_cache_ttl_seconds(self) -> int:
        """Get topology cache TTL in seconds."""
        return self.topology_cache_ttl_hours * 60 * 60

    @property
    def redis_url(self) -> str:
        """Get Redis connection URL."""
        if self.redis_password:
            return f"redis://:{self.redis_password}@{self.redis_host}:{self.redis_port}/{self.redis_db}"
        return f"redis://{self.redis_host}:{self.redis_port}/{self.redis_db}"


# Global settings instance
settings = Settings()
