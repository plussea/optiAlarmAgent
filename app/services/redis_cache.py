"""Redis cache service for session and topology caching."""
import json
from typing import Any

import redis
import structlog

from app.config import settings

logger = structlog.get_logger()


class RedisCache:
    """Redis cache manager for fault location sessions."""

    def __init__(
        self,
        host: str | None = None,
        port: int | None = None,
        db: int | None = None,
        password: str | None = None,
    ):
        """Initialize Redis connection.

        Args:
            host: Redis host (defaults to settings)
            port: Redis port (defaults to settings)
            db: Redis database (defaults to settings)
            password: Redis password (defaults to settings)
        """
        self.host = host or settings.redis_host
        self.port = port or settings.redis_port
        self.db = db if db is not None else settings.redis_db
        self.password = password or settings.redis_password
        self.client: redis.Redis | None = None

    def connect(self) -> None:
        """Establish Redis connection."""
        try:
            self.client = redis.Redis(
                host=self.host,
                port=self.port,
                db=self.db,
                password=self.password,
                decode_responses=True,
            )
            self.client.ping()
            logger.info("redis_connected", host=self.host, port=self.port)
        except redis.ConnectionError as e:
            logger.error("redis_connection_failed", error=str(e))
            raise

    def close(self) -> None:
        """Close Redis connection."""
        if self.client:
            self.client.close()
            logger.info("redis_disconnected")

    def set_session(
        self,
        session_id: str,
        context: dict[str, Any],
        ttl: int | None = None,
    ) -> bool:
        """Cache fault location session context.

        Args:
            session_id: Unique session identifier
            context: Session context data
            ttl: Time to live in seconds (defaults to settings)

        Returns:
            True if successful
        """
        if not self.client:
            self.connect()

        ttl = ttl or settings.session_ttl_seconds
        key = f"fault_location:{session_id}"

        try:
            self.client.setex(key, ttl, json.dumps(context))
            logger.info("session_cached", session_id=session_id, ttl=ttl)
            return True
        except redis.RedisError as e:
            logger.error("session_cache_failed", session_id=session_id, error=str(e))
            return False

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        """Retrieve cached session context.

        Args:
            session_id: Session identifier

        Returns:
            Session context or None if not found/expired
        """
        if not self.client:
            self.connect()

        key = f"fault_location:{session_id}"

        try:
            data = self.client.get(key)
            if data:
                logger.info("session_retrieved", session_id=session_id)
                return json.loads(data)
            logger.warning("session_not_found", session_id=session_id)
            return None
        except redis.RedisError as e:
            logger.error("session_retrieve_failed", session_id=session_id, error=str(e))
            return None

    def archive_session(
        self,
        session_id: str,
        case_id: str,
        archive_ttl: int = 30 * 24 * 60 * 60,  # 30 days
    ) -> bool:
        """Archive session after case recycling.

        Args:
            session_id: Session identifier
            case_id: Associated case ID
            archive_ttl: Archive retention time

        Returns:
            True if successful
        """
        if not self.client:
            self.connect()

        session_key = f"fault_location:{session_id}"
        archive_key = f"archived:{session_id}"

        try:
            # Store archive reference
            self.client.setex(archive_key, archive_ttl, case_id)
            # Delete active session
            self.client.delete(session_key)
            logger.info("session_archived", session_id=session_id, case_id=case_id)
            return True
        except redis.RedisError as e:
            logger.error("session_archive_failed", session_id=session_id, error=str(e))
            return False

    def is_archived(self, session_id: str) -> str | None:
        """Check if session has been archived.

        Args:
            session_id: Session identifier

        Returns:
            Case ID if archived, None otherwise
        """
        if not self.client:
            self.connect()

        key = f"archived:{session_id}"

        try:
            return self.client.get(key)
        except redis.RedisError:
            return None

    def cache_topology(
        self,
        device_id: str,
        topology_data: dict[str, Any],
        ttl: int | None = None,
    ) -> bool:
        """Cache device topology information.

        Args:
            device_id: Device identifier
            topology_data: Topology data
            ttl: Time to live in seconds (defaults to settings)

        Returns:
            True if successful
        """
        if not self.client:
            self.connect()

        ttl = ttl or settings.topology_cache_ttl_seconds
        key = f"topology:{device_id}"

        try:
            self.client.setex(key, ttl, json.dumps(topology_data))
            return True
        except redis.RedisError as e:
            logger.error("topology_cache_failed", device_id=device_id, error=str(e))
            return False

    def get_topology(self, device_id: str) -> dict[str, Any] | None:
        """Retrieve cached topology information.

        Args:
            device_id: Device identifier

        Returns:
            Topology data or None if not found
        """
        if not self.client:
            self.connect()

        key = f"topology:{device_id}"

        try:
            data = self.client.get(key)
            return json.loads(data) if data else None
        except redis.RedisError:
            return None

    def delete_session(self, session_id: str) -> bool:
        """Delete session from cache.

        Args:
            session_id: Session identifier

        Returns:
            True if deleted or not found
        """
        if not self.client:
            self.connect()

        key = f"fault_location:{session_id}"

        try:
            self.client.delete(key)
            return True
        except redis.RedisError as e:
            logger.error("session_delete_failed", session_id=session_id, error=str(e))
            return False


# Global instance
redis_cache = RedisCache()
