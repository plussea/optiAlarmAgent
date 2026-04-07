"""Services layer for external integrations."""
from app.services.embedding import create_case_text, embedding_service
from app.services.neo4j_client import neo4j_manager, Neo4jManager
from app.services.redis_cache import redis_cache, RedisCache

__all__ = [
    "Neo4jManager",
    "neo4j_manager",
    "RedisCache",
    "redis_cache",
    "embedding_service",
    "create_case_text",
]
