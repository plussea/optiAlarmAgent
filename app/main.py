"""FastAPI main application for optiRCAgent."""
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.config import settings
from app.services.embedding import embedding_service
from app.services.neo4j_client import neo4j_manager
from app.services.redis_cache import redis_cache

logger = structlog.get_logger()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager.

    Handles startup and shutdown events:
    - Startup: Connect to Neo4j, Redis, load embedding model
    - Shutdown: Close all connections
    """
    # Startup
    logger.info(
        "application_startup",
        name=settings.app_name,
        version=settings.app_version,
    )

    # Connect to Neo4j
    try:
        neo4j_manager.connect()
        neo4j_manager.init_schema()
        logger.info("neo4j_initialized")
    except Exception as e:
        logger.error("neo4j_init_failed", error=str(e))
        # Continue without Neo4j - some endpoints may fail

    # Connect to Redis
    try:
        redis_cache.connect()
        logger.info("redis_initialized")
    except Exception as e:
        logger.error("redis_init_failed", error=str(e))

    # Initialize embedding model (lazy load on first use)
    try:
        # Just access the property to trigger loading
        _ = embedding_service.model
        logger.info("embedding_service_initialized")
    except Exception as e:
        logger.error("embedding_service_init_failed", error=str(e))

    logger.info("application_startup_complete")

    yield

    # Shutdown
    logger.info("application_shutdown")

    # Close Neo4j connection
    try:
        neo4j_manager.close()
        logger.info("neo4j_disconnected")
    except Exception as e:
        logger.error("neo4j_disconnect_failed", error=str(e))

    # Close Redis connection
    try:
        redis_cache.close()
        logger.info("redis_disconnected")
    except Exception as e:
        logger.error("redis_disconnect_failed", error=str(e))

    logger.info("application_shutdown_complete")


def create_app() -> FastAPI:
    """Create and configure FastAPI application.

    Returns:
        Configured FastAPI app
    """
    app = FastAPI(
        title=settings.app_name,
        description="Optical Network Fault Root Cause Location Agent using LATS",
        version=settings.app_version,
        lifespan=lifespan,
        docs_url="/docs" if settings.debug else None,
        redoc_url="/redoc" if settings.debug else None,
    )

    # Add CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # Configure appropriately for production
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Include routes
    app.include_router(router)

    return app


# Create the application instance
app = create_app()


@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "name": settings.app_name,
        "version": settings.app_version,
        "description": "Optical Network Fault Root Cause Location Agent",
        "docs": "/docs",
        "health": "/health",
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app.main:app",
        host=settings.api_host,
        port=settings.api_port,
        workers=settings.api_workers,
        reload=settings.debug,
    )
