"""Neo4j database client and manager."""
from typing import Any

from neo4j import GraphDatabase
from neo4j.exceptions import Neo4jError, ServiceUnavailable
import structlog

from app.config import settings

logger = structlog.get_logger()


class Neo4jManager:
    """Neo4j database manager for causal chain operations."""

    def __init__(self, uri: str | None = None, user: str | None = None, password: str | None = None):
        """Initialize Neo4j connection.

        Args:
            uri: Neo4j bolt URI (defaults to settings)
            user: Neo4j username (defaults to settings)
            password: Neo4j password (defaults to settings)
        """
        self.uri = uri or settings.neo4j_uri
        self.user = user or settings.neo4j_user
        self.password = password or settings.neo4j_password
        self.driver = None

    def connect(self) -> None:
        """Establish connection to Neo4j."""
        try:
            self.driver = GraphDatabase.driver(
                self.uri, auth=(self.user, self.password)
            )
            # Verify connection
            self.driver.verify_connectivity()
            logger.info("neo4j_connected", uri=self.uri)
        except ServiceUnavailable as e:
            logger.error("neo4j_connection_failed", error=str(e))
            raise

    def close(self) -> None:
        """Close Neo4j connection."""
        if self.driver:
            self.driver.close()
            logger.info("neo4j_disconnected")

    def init_schema(self) -> None:
        """Initialize database schema with constraints and indexes."""
        if not self.driver:
            self.connect()

        with self.driver.session() as session:
            # Create constraints
            try:
                session.run("""
                    CREATE CONSTRAINT alarm_node_id IF NOT EXISTS
                    FOR (n:AlarmNode) REQUIRE n.node_id IS UNIQUE
                """)
                logger.info("constraint_created", type="alarm_node_id")
            except Neo4jError as e:
                logger.warning("constraint_creation_failed", error=str(e))

            try:
                session.run("""
                    CREATE CONSTRAINT device_id IF NOT EXISTS
                    FOR (d:Device) REQUIRE d.device_id IS UNIQUE
                """)
                logger.info("constraint_created", type="device_id")
            except Neo4jError as e:
                logger.warning("constraint_creation_failed", error=str(e))

            try:
                session.run("""
                    CREATE CONSTRAINT case_id IF NOT EXISTS
                    FOR (c:Case) REQUIRE c.case_id IS UNIQUE
                """)
                logger.info("constraint_created", type="case_id")
            except Neo4jError as e:
                logger.warning("constraint_creation_failed", error=str(e))

            # Create vector index for case embeddings
            try:
                session.run("""
                    CREATE VECTOR INDEX case_vector_index IF NOT EXISTS
                    FOR (c:Case) ON (c.embedding)
                    OPTIONS {indexConfig: {
                        `vector.dimensions`: 1024,
                        `vector.similarity_function`: 'cosine'
                    }}
                """)
                logger.info("vector_index_created")
            except Neo4jError as e:
                logger.warning("vector_index_creation_failed", error=str(e))

            # Create fulltext index for alarm text search
            try:
                session.run("""
                    CREATE FULLTEXT INDEX alarm_text_index IF NOT EXISTS
                    FOR (n:AlarmNode) ON EACH [n.alarm_code, n.description]
                """)
                logger.info("fulltext_index_created")
            except Neo4jError as e:
                logger.warning("fulltext_index_creation_failed", error=str(e))

    def get_causal_chain(
        self,
        node_id: str,
        alarm_codes: list[str],
        time_start: str,
        time_end: str,
        max_depth: int = 3,
    ) -> list[dict[str, Any]]:
        """Get causal chain by traversing CAUSES relationships.

        Args:
            node_id: Starting node ID
            alarm_codes: List of alarm codes to match
            time_start: Start time (ISO8601)
            time_end: End time (ISO8601)
            max_depth: Maximum traversal depth

        Returns:
            List of causal paths with nodes and depth
        """
        query = """
        MATCH path = (start:AlarmNode {node_id: $node_id})-[:CAUSES*1..$depth]->(root:AlarmNode)
        WHERE ALL(a IN nodes(path)
              WHERE a.timestamp >= datetime($start)
              AND a.timestamp <= datetime($end)
              AND a.alarm_code IN $codes)
        WITH path, nodes(path) as nodelist, relationships(path) as rels,
             [n IN nodes(path) | n.timestamp] as timestamps
        // Temporal validation: ensure timestamps are in causal order
        WHERE ALL(i IN range(0, size(timestamps)-2)
              WHERE timestamps[i] <= timestamps[i+1])
        RETURN [n IN nodelist | {
            node_id: n.node_id,
            alarm_code: n.alarm_code,
            timestamp: toString(n.timestamp),
            severity: n.severity,
            device_type: n.device_type
        }] as causal_path,
        length(path) as depth
        ORDER BY depth DESC
        LIMIT 5
        """

        with self.driver.session() as session:
            result = session.run(
                query,
                node_id=node_id,
                depth=max_depth,
                codes=alarm_codes,
                start=time_start,
                end=time_end,
            )
            return [dict(record) for record in result]

    def vector_search_cases(
        self,
        embedding: list[float],
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        similarity_threshold: float = 0.75,
    ) -> list[dict[str, Any]]:
        """Search similar cases using vector similarity.

        Args:
            embedding: Query embedding vector
            top_k: Number of results to return
            filters: Optional filters (region, device_type, etc.)
            similarity_threshold: Minimum similarity score

        Returns:
            List of similar cases with scores
        """
        # Build dynamic query with filters
        conditions = ["score >= $threshold"]
        params: dict[str, Any] = {
            "embedding": embedding,
            "top_k": top_k,
            "threshold": similarity_threshold,
        }

        if filters:
            if "region" in filters:
                conditions.append("node.region = $region")
                params["region"] = filters["region"]
            if "device_type" in filters:
                conditions.append("node.device_type = $device_type")
                params["device_type"] = filters["device_type"]
            if "feedback_type" in filters:
                conditions.append("node.feedback_type = $feedback_type")
                params["feedback_type"] = filters["feedback_type"]

        where_clause = " AND ".join(conditions)

        query = f"""
        CALL db.index.vector.queryNodes('case_vector_index', $top_k, $embedding)
        YIELD node, score
        WHERE {where_clause}
        RETURN node.case_id as case_id,
               node.root_cause as root_cause,
               node.actual_root_cause as actual_root_cause,
               node.description as description,
               node.feedback_type as feedback_type,
               node.created_at as created_at,
               score as similarity
        ORDER BY score DESC
        """

        with self.driver.session() as session:
            result = session.run(query, **params)
            return [dict(record) for record in result]

    def store_case(
        self,
        case_data: dict[str, Any],
        embedding: list[float],
    ) -> str:
        """Store a case node with embedding.

        Args:
            case_data: Case data dict with case_id, type, etc.
            embedding: Vector embedding of the case

        Returns:
            Created case ID
        """
        query = """
        CREATE (c:Case {
            case_id: $case_id,
            type: $type,
            compressed_alarms: $compressed,
            root_cause: $root_cause,
            actual_root_cause: $actual_root,
            embedding: $embedding,
            created_at: datetime(),
            feedback_type: $feedback_type,
            operator_notes: $notes,
            tags: $tags
        })
        WITH c
        // Link to involved alarm nodes
        UNWIND $involved_nodes as node_id
        OPTIONAL MATCH (n:AlarmNode {node_id: node_id})
        FOREACH (ignoreMe IN CASE WHEN n IS NOT NULL THEN [1] ELSE [] END |
            MERGE (c)-[:REFERENCES]->(n)
        )
        RETURN c.case_id as case_id
        """

        with self.driver.session() as session:
            result = session.run(
                query,
                case_id=case_data["case_id"],
                type=case_data["type"],
                compressed=case_data.get("compressed", ""),
                root_cause=case_data.get("root_cause", ""),
                actual_root=case_data.get("actual_root_cause"),
                feedback_type=case_data.get("feedback_type", ""),
                notes=case_data.get("notes", ""),
                tags=case_data.get("tags", []),
                involved_nodes=case_data.get("involved_nodes", []),
                embedding=embedding,
            )
            record = result.single()
            return record["case_id"] if record else case_data["case_id"]

    def add_case_relationships(
        self,
        case_id: str,
        feedback_type: str,
        predicted_nodes: list[str],
        actual_root: str | None = None,
    ) -> None:
        """Add relationships between case and alarm nodes.

        Args:
            case_id: Case ID
            feedback_type: Type of feedback
            predicted_nodes: Nodes that were predicted
            actual_root: Actual root cause (for negative feedback)
        """
        if feedback_type == "success":
            # Add VALIDATES relationships (strengthen correct path)
            query = """
            MATCH (c:Case {case_id: $case_id})
            UNWIND $nodes as node_id
            MATCH (n:AlarmNode {node_id: node_id})
            MERGE (c)-[r:VALIDATES]->(n)
            ON CREATE SET r.weight = 1.0
            ON MATCH SET r.weight = r.weight + 0.1
            """
        else:
            # Add PREDICTED_INCORRECTLY relationships
            query = """
            MATCH (c:Case {case_id: $case_id})
            UNWIND $nodes as node_id
            MATCH (n:AlarmNode {node_id: node_id})
            MERGE (c)-[:PREDICTED_INCORRECTLY]->(n)
            """

        with self.driver.session() as session:
            session.run(query, case_id=case_id, nodes=predicted_nodes)

            # Add ACTUAL_ROOT_IS for negative feedback
            if actual_root and feedback_type in ["false_negative", "partial"]:
                session.run("""
                    MATCH (c:Case {case_id: $case_id})
                    OPTIONAL MATCH (real:AlarmNode {node_id: $actual_root})
                    FOREACH (ignoreMe IN CASE WHEN real IS NOT NULL THEN [1] ELSE [] END |
                        MERGE (c)-[:ACTUAL_ROOT_IS]->(real)
                    )
                """, case_id=case_id, actual_root=actual_root)

    def check_topology_connectivity(
        self,
        node_ids: list[str],
    ) -> dict[str, bool]:
        """Check if devices are topologically connected.

        Args:
            node_ids: List of node IDs to check

        Returns:
            Dict mapping node pairs to connectivity status
        """
        if len(node_ids) < 2:
            return {}

        query = """
        UNWIND $pairs as pair
        MATCH (d1:Device {device_id: pair[0]}), (d2:Device {device_id: pair[1]})
        CALL apoc.algo.dijkstra(d1, d2, 'CONNECTS', 'distance') YIELD path, weight
        RETURN pair, CASE WHEN path IS NOT NULL THEN true ELSE false END as connected
        """

        # Generate all pairs
        pairs = [[node_ids[i], node_ids[j]]
                 for i in range(len(node_ids))
                 for j in range(i + 1, len(node_ids))]

        with self.driver.session() as session:
            result = session.run(query, pairs=pairs)
            return {tuple(r["pair"]): r["connected"] for r in result}

    def create_alarm_node(self, node_data: dict[str, Any]) -> str:
        """Create or merge an alarm node.

        Args:
            node_data: Alarm node properties

        Returns:
            Node ID
        """
        query = """
        MERGE (n:AlarmNode {node_id: $node_id})
        SET n.alarm_code = $alarm_code,
            n.timestamp = datetime($timestamp),
            n.severity = $severity,
            n.device_type = $device_type,
            n.location = $location,
            n.description = $description
        RETURN n.node_id as node_id
        """

        with self.driver.session() as session:
            result = session.run(
                query,
                node_id=node_data["node_id"],
                alarm_code=node_data.get("alarm_code", ""),
                timestamp=node_data.get("timestamp", ""),
                severity=node_data.get("severity", ""),
                device_type=node_data.get("device_type"),
                location=node_data.get("location"),
                description=node_data.get("description"),
            )
            record = result.single()
            return record["node_id"] if record else node_data["node_id"]


# Global instance
neo4j_manager = Neo4jManager()
