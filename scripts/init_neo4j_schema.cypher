// Neo4j Schema Initialization for optiRCAgent
// Run this script in Neo4j Browser or via cypher-shell

// ============================================
// 1. Constraints (Uniqueness)
// ============================================

// Alarm node constraint
CREATE CONSTRAINT alarm_node_id IF NOT EXISTS
FOR (n:AlarmNode) REQUIRE n.node_id IS UNIQUE;

// Device constraint
CREATE CONSTRAINT device_id IF NOT EXISTS
FOR (d:Device) REQUIRE d.device_id IS UNIQUE;

// Case constraint
CREATE CONSTRAINT case_id IF NOT EXISTS
FOR (c:Case) REQUIRE c.case_id IS UNIQUE;

// ============================================
// 2. Vector Index for Case Retrieval
// ============================================

CREATE VECTOR INDEX case_vector_index IF NOT EXISTS
FOR (c:Case) ON (c.embedding)
OPTIONS {indexConfig: {
    `vector.dimensions`: 1024,
    `vector.similarity_function`: 'cosine'
}};

// ============================================
// 3. Full-text Index for Alarm Search
// ============================================

CREATE FULLTEXT INDEX alarm_text_index IF NOT EXISTS
FOR (n:AlarmNode) ON EACH [n.alarm_code, n.description];

// ============================================
// 4. Example Data (Optional - for testing)
// ============================================

// Create sample devices
MERGE (olt1:Device {device_id: 'OLT-01', type: 'OLT', region: 'North', rack: 'R01'})
MERGE (olt2:Device {device_id: 'OLT-02', type: 'OLT', region: 'South', rack: 'R02'})
MERGE (onu1:Device {device_id: 'ONU-01', type: 'ONU', region: 'North', parent: 'OLT-01'})
MERGE (onu2:Device {device_id: 'ONU-02', type: 'ONU', region: 'North', parent: 'OLT-01'})
MERGE (onu3:Device {device_id: 'ONU-03', type: 'ONU', region: 'South', parent: 'OLT-02'});

// Create sample topology connections
MATCH (olt1:Device {device_id: 'OLT-01'})
MATCH (onu1:Device {device_id: 'ONU-01'})
MATCH (onu2:Device {device_id: 'ONU-02'})
MERGE (olt1)-[:CONNECTS {type: 'fiber', distance_km: 5.2}]->(onu1)
MERGE (olt1)-[:CONNECTS {type: 'fiber', distance_km: 3.8}]->(onu2);

MATCH (olt2:Device {device_id: 'OLT-02'})
MATCH (onu3:Device {device_id: 'ONU-03'})
MERGE (olt2)-[:CONNECTS {type: 'fiber', distance_km: 4.5}]->(onu3);

// Create sample alarm causal relationships
MERGE (alarm1:AlarmNode {
    node_id: 'ALARM_OLT01_LOS_001',
    device_id: 'OLT-01',
    alarm_code: 'LOS',
    timestamp: datetime('2026-04-08T10:00:00'),
    severity: 'Critical',
    device_type: 'OLT'
})
MERGE (alarm2:AlarmNode {
    node_id: 'ALARM_ONU01_LOS_001',
    device_id: 'ONU-01',
    alarm_code: 'LOS',
    timestamp: datetime('2026-04-08T10:00:15'),
    severity: 'Major',
    device_type: 'ONU'
})
MERGE (alarm3:AlarmNode {
    node_id: 'ALARM_ONU02_LOW_001',
    device_id: 'ONU-02',
    alarm_code: 'LOW_OPTICAL',
    timestamp: datetime('2026-04-08T10:00:20'),
    severity: 'Minor',
    device_type: 'ONU'
})

// Create CAUSES relationships
MERGE (alarm1)-[:CAUSES {confidence: 0.95, mechanism: 'optical_power_loss'}]->(alarm2)
MERGE (alarm1)-[:CAUSES {confidence: 0.90, mechanism: 'optical_power_loss'}]->(alarm3);

// Link alarms to devices
MATCH (a1:AlarmNode {node_id: 'ALARM_OLT01_LOS_001'})
MATCH (d1:Device {device_id: 'OLT-01'})
MERGE (a1)-[:BELONGS_TO]->(d1);

MATCH (a2:AlarmNode {node_id: 'ALARM_ONU01_LOS_001'})
MATCH (d2:Device {device_id: 'ONU-01'})
MERGE (a2)-[:BELONGS_TO]->(d2);

MATCH (a3:AlarmNode {node_id: 'ALARM_ONU02_LOW_001'})
MATCH (d3:Device {device_id: 'ONU-02'})
MERGE (a3)-[:BELONGS_TO]->(d3);

// ============================================
// 5. Sample Cases (with zero embeddings - update with real embeddings)
// ============================================

MERGE (case1:Case:PositiveCase {
    case_id: 'CASE_20260401_001',
    type: 'positive',
    compressed_alarms: 'OLT-01 LOS affecting 2 ONUs',
    root_cause: 'OLT-01',
    feedback_type: 'success',
    created_at: datetime('2026-04-01T10:00:00'),
    operator_notes: 'Fiber cable cut at junction box',
    embedding: [0.0]  // Replace with actual embedding via Python script
});

// ============================================
// 6. Indexes for Performance
// ============================================

CREATE INDEX alarm_timestamp IF NOT EXISTS
FOR (n:AlarmNode) ON (n.timestamp);

CREATE INDEX alarm_device_id IF NOT EXISTS
FOR (n:AlarmNode) ON (n.device_id);

CREATE INDEX case_created_at IF NOT EXISTS
FOR (c:Case) ON (c.created_at);

// ============================================
// Verification Queries
// ============================================

// Check all constraints
SHOW CONSTRAINTS;

// Check all indexes
SHOW INDEXES;

// Check sample data
MATCH (n:AlarmNode) RETURN n LIMIT 5;
MATCH (d:Device) RETURN d LIMIT 5;
MATCH (c:Case) RETURN c LIMIT 5;

// Test causal chain query
MATCH path = (start:AlarmNode {device_id: 'OLT-01'})-[:CAUSES*1..3]->(root:AlarmNode)
RETURN [n IN nodes(path) | n.node_id] as causal_path, length(path) as depth;
