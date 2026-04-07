```markdown
# 光网络故障定位 Agent (Optical-Fault-LATS) - 详细开发规范

## 1. 项目概述

构建基于 **LATS (Language Agent Tree Search)** 模式的光网络故障根因定位系统。  
核心特征：
- **分枝探索**：对候选故障节点并行执行因果链推理（ReAct + 图遍历）
- **双源检索**：结合图知识库遍历（结构化因果）+ 向量相似度（历史案例）
- **Skill 化架构**：图遍历、案例检索、案例回收封装为独立可复用 Skills
- **人工闭环**：案例回收通过独立 API 人工触发，不入主流程

技术栈：**LangGraph** (编排) + **Neo4j** (图+向量) + **FastAPI** (服务) + **Redis** (缓存)

---

## 2. 系统架构

### 2.1 分层架构

| 层级 | 组件 | 职责 |
|------|------|------|
| **编排层** | LangGraph StateMachine | 实现 LATS 流程：压缩→分枝→并行探索→聚合 |
| **Skill 层** | 3个标准 Tools | CausalChainSkill(图遍历)、CaseRetrievalSkill(向量检索)、CaseRecycleSkill(案例回收) |
| **数据层** | Neo4j 5.x | 统一存储：告警因果图(拓扑)、历史案例节点、Vector Index(案例embedding) |
| **缓存层** | Redis | Session 上下文缓存(7天)、高频图结构缓存 |
| **服务层** | FastAPI | RESTful API + Skill 独立接口 |

### 2.2 LATS 状态机 (LangGraph)

状态定义：
```python
class FaultLocationState(TypedDict):
    # 输入
    raw_alarms: Dict                      # 原始告警日志
    compressed_alarms: Dict               # 告警压缩结果(时序+拓扑聚合)
    
    # 树搜索层 (分枝探索)
    candidate_nodes: List[Dict]           # 候选节点列表 [{id, alarms, severity}]
    causal_chains: Annotated[List[Dict], add]  # 各分枝图遍历结果(并行写入)
    
    # 知识增强层
    similar_cases: List[Dict]             # 向量检索历史案例(Top-K)
    
    # 聚合输出
    root_cause: str                       # 最终根因设备ID
    reasoning: str                        # 推理路径说明
    confidence: Literal["high", "medium", "low"]
    session_id: str                       # 定位会话ID(用于后续回收)
```

图结构：
```
compress -> select_candidates -> [parallel_causal_search + vector_search] -> aggregate -> END
```

关键：分枝节点 `parallel_causal_search` 使用 **Map-Reduce** 模式，对每个候选节点并行调用 `CausalChainSkill`。

---

## 3. 核心 Skill 详细设计

### 3.1 Skill 1: CausalChainSkill (图遍历)

**职责**：从候选节点出发，沿知识图谱逆向遍历告警因果链（CAUSES 关系）。

**输入 Schema**:
```python
class CausalChainInput(BaseModel):
    candidate_node_id: str          # 候选节点ID (如 "OLT-03")
    alarm_codes: List[str]          # 该节点当前告警码列表 ["LOS", "LOW_OPTICAL"]
    time_window: Tuple[str, str]    # 时间窗口 (ISO格式)
    max_depth: int = 3              # 因果链最大深度
```

**输出 Schema**:
```python
class CausalChainOutput(BaseModel):
    chain_id: str                   # 唯一标识
    causal_path: List[Dict]         # 路径节点 [{node_id, alarm_code, timestamp, severity}]
    root_cause_candidates: List[str] # 可能的根因节点ID列表
    topology_valid: bool            # 拓扑可达性校验结果
    temporal_consistency_score: float  # 时序一致性分数(0-1)
```

**核心实现逻辑**:
1. **Cypher 查询** (逆向遍历+时序约束):
```cypher
MATCH path = (start:AlarmNode {node_id: $node_id})-[:CAUSES*1..$depth]->(root:AlarmNode)
WHERE ALL(a IN nodes(path) 
      WHERE a.timestamp >= $start_time AND a.timestamp <= $end_time
      AND a.alarm_code IN $alarm_codes)
WITH path, nodes(path) as nodelist, relationships(path) as rels
// 检查因果时序：根因时间必须早于衍生告警
WHERE ALL(i IN range(0, size(rels)-1) 
      WHERE nodelist[i].timestamp <= nodelist[i+1].timestamp)
RETURN [n IN nodelist | {
    node_id: n.node_id,
    alarm_code: n.alarm_code,
    timestamp: n.timestamp,
    severity: n.severity,
    device_type: n.device_type
}] as causal_path,
length(path) as depth
ORDER BY depth DESC
LIMIT 5
```

2. **拓扑校验**: 检查路径上的设备是否在物理拓扑连通（避免跨断链虚假因果）。
3. **时序校验**: 计算根因告警与衍生告警的时间差是否符合光传播延迟（如光纤长度/光速）。

**Python 伪代码**:
```python
class CausalChainSkill(BaseTool):
    name = "causal_chain_search"
    args_schema = CausalChainInput
    
    def _run(self, input: CausalChainInput) -> CausalChainOutput:
        # 1. 执行 Cypher
        records = self.neo4j_session.run(QUERY, **input.dict())
        paths = [r["causal_path"] for r in records]
        
        # 2. 拓扑校验 (检查设备连通性)
        valid = self._check_topology(paths)
        
        # 3. 时序评分 (根因时间早于衍生告警)
        temporal_score = self._calc_temporal_order(paths)
        
        return CausalChainOutput(
            chain_id=f"chain_{input.candidate_node_id}",
            causal_path=paths[0] if paths else [],
            root_cause_candidates=[p[-1]["node_id"] for p in paths if p],
            topology_valid=valid,
            temporal_consistency_score=temporal_score
        )
```

---

### 3.2 Skill 2: CaseRetrievalSkill (向量相似度检索)

**职责**：基于压缩后的告警文本，检索历史上相似故障案例。

**输入 Schema**:
```python
class CaseRetrievalInput(BaseModel):
    compressed_alarm_text: str      # 压缩后的告警描述文本
    top_k: int = 5                  # 返回案例数
    filters: Optional[Dict] = None  # 过滤条件 {"region": "华南", "device_type": "OLT"}
```

**输出 Schema**:
```python
class CaseRetrievalOutput(BaseModel):
    cases: List[Dict]               # 案例列表 [{case_id, root_cause, similarity, description}]
    pattern_summary: str            # 聚类后的典型模式摘要
    confidence_distribution: List[float]  # 相似度分布
```

**核心实现逻辑**:
1. **Embedding 生成**: 使用 SentenceTransformer (如 `BAAI/bge-large-zh`) 或 OpenAI Embedding。
2. **Neo4j Vector Search**:
```cypher
CALL db.index.vector.queryNodes('case_vector_index', $top_k, $embedding)
YIELD node, score
WHERE score > 0.75
  AND ($region IS NULL OR node.region = $region)
  AND ($device_type IS NULL OR node.device_type = $device_type)
RETURN node.case_id as case_id,
       node.root_cause as root_cause,
       node.description as description,
       score as similarity
ORDER BY score DESC
```
3. **模式提取**: 对返回的案例进行简单聚类，提取共性模式（如 "80%案例根因为光模块故障"）。

---

### 3.3 Skill 3: CaseRecycleSkill (案例回收)

**职责**：将故障定位结果（成功/失败）回收至知识图谱，支持人工触发。

**输入 Schema**:
```python
class CaseRecycleInput(BaseModel):
    # 方式1: 通过session_id自动拉取 (推荐)
    session_id: Optional[str] = None
    
    # 方式2: 直接传入完整上下文 (批量导入用)
    context: Optional[Dict] = None
    
    feedback_type: Literal["success", "false_positive", "false_negative", "partial"]
    operator_notes: str = ""
    actual_root_cause: Optional[str] = None  # 反馈为失败时必填
    tags: List[str] = []  # 自定义标签
```

**输出 Schema**:
```python
class CaseRecycleOutput(BaseModel):
    status: Literal["stored", "queued", "failed"]
    case_id: Optional[str]
    message: str
```

**存储策略**:
1. **成功案例** (`success`):
   - 创建 `Case:PositiveCase` 节点
   - 建立 `VALIDATES` 关系到因果链节点（强化正确路径）
   - 建立 `ROOT_CAUSE_IS` 关系到实际根因节点

2. **失败案例** (`false_negative`/`partial`):
   - 创建 `Case:NegativeCase` 节点
   - 存储 `actual_root_cause` 字段
   - 建立 `PREDICTED_INCORRECTLY` 关系到错误预测的节点（用于后续对比学习）
   - 建立 `ACTUAL_ROOT_IS` 关系到真实根因（如果提供）

3. **误报** (`false_positive`):
   - 创建 `Case:FalsePositive` 节点，标记 `noise_pattern=true`

**Redis 缓存策略**:
- 主流程在 `aggregate` 节点将完整上下文写入 Redis，Key: `fault_location:{session_id}`，TTL: 7天
- Skill 优先通过 `session_id` 拉取上下文；若直接传入 `context` 则跳过 Redis
- 成功写入 Neo4j 后，删除 Redis Key 或标记为已归档

**异步支持**:
- 若注入 Celery，`status` 返回 `"queued"`，实际写入异步执行
- 否则同步写入，返回 `"stored"`

---

## 4. 主流程 (LangGraph) 实现规范

### 4.1 节点实现细节

**Node 1: compress_alarms**
- 输入: `raw_alarms` (列表，含时间戳、设备ID、告警码、严重级别)
- 逻辑: 
  1. 按设备类型和拓扑邻近性聚类告警（同一 OLT 下的 ONU 告警合并）
  2. 时序压缩：将 5分钟内的关联告警合并为单个压缩事件
  3. 生成 `compressed_alarms` (JSON 摘要) 和 `time_window`
- 输出: 更新 `compressed_alarms`

**Node 2: select_candidates**
- 基于压缩后告警，选择根因候选节点：
  1. 提取产生原始告警的所有设备节点
  2. 按严重级别排序 (Critical > Major > Minor)
  3. 限制 Top 5-8 个节点（避免分枝爆炸）
- 输出: `candidate_nodes` 列表

**Node 3: parallel_causal_search (Map-Reduce)**
- 使用 `Send` 语法实现并行:
```python
def parallel_causal_search(state):
    return [
        Send("causal_chain_skill", {
            "candidate_node_id": node["id"],
            "alarm_codes": node["alarms"],
            "time_window": state["compressed_alarms"]["time_window"]
        })
        for node in state["candidate_nodes"]
    ]
```
- 收集所有 Skill 返回的 `CausalChainOutput`，写入 `causal_chains`

**Node 4: vector_search** (与 Node 3 并行)
- 调用 `CaseRetrievalSkill`，输入 `compressed_alarm_text`
- 结果写入 `similar_cases`

**Node 5: aggregate (聚合决策)**
- **Prompt 工程** (关键，替代评分机制):
```
你是一名光网络故障分析专家。基于以下信息确定最终根因：

## 告警摘要
{compressed_alarms}

## 候选路径分析 (图遍历结果)
{for each chain in causal_chains:
  - 候选根因: {chain.root_cause_candidates[0]}
  - 因果路径: {chain.causal_path}
  - 拓扑校验: {'通过' if chain.topology_valid else '异常'}
  - 时序一致性: {chain.temporal_consistency_score}
}

## 历史相似案例
{for case in similar_cases:
  - 案例 {case.case_id}: 根因 {case.root_cause} (相似度 {case.similarity})
}

## 决策规则
1. 优先选择拓扑校验通过且时序一致性高的候选
2. 若历史案例与某候选根因一致，增强该候选可信度
3. 若多候选接近，输出 Top-2 并建议排查优先级

输出 JSON:
{
  "root_cause": "设备ID-告警码",
  "confidence": "high/medium/low",
  "reasoning": "详细推理过程",
  "alternative": "备选根因(可选)"
}
```
- **Session 缓存**: 生成 `session_id`，将完整上下文写入 Redis (Key: `fault_location:{session_id}`，TTL: 7天)
- 返回: `root_cause`, `reasoning`, `confidence`, `session_id`

### 4.2 图边定义
```python
builder.add_edge("compress", "select_candidates")
builder.add_edge("select_candidates", "parallel_causal_search")
builder.add_edge("select_candidates", "vector_search")
builder.add_edge(["parallel_causal_search", "vector_search"], "aggregate")
builder.add_edge("aggregate", END)
```

---

## 5. API 接口定义 (FastAPI)

### 5.1 主定位接口

```python
@app.post("/api/v1/faults/locate")
async def locate_fault(request: AlarmInput) -> LocationResponse:
    """
    执行 LATS 故障定位流程
    """
    # 调用 LangGraph Agent
    result = await agent.ainvoke({
        "raw_alarms": request.alarms,
        "compressed_alarms": None,
        "candidate_nodes": [],
        "causal_chains": [],
        "similar_cases": [],
        "root_cause": "",
        "reasoning": "",
        "confidence": "low",
        "session_id": ""
    })
    return LocationResponse(
        root_cause=result["root_cause"],
        confidence=result["confidence"],
        reasoning=result["reasoning"],
        session_id=result["session_id"],
        causal_chains=result["causal_chains"],  # 可选返回供前端展示
        similar_cases=result["similar_cases"]
    )
```

### 5.2 案例回收接口 (Skill 独立暴露)

```python
@app.post("/api/v1/cases/recycle")
async def recycle_case(request: CaseRecycleInput) -> CaseRecycleOutput:
    """
    人工触发案例回收 Skill
    示例:
    - 成功: {"session_id": "xxx", "feedback_type": "success"}
    - 修正: {"session_id": "xxx", "feedback_type": "false_negative", "actual_root_cause": "OLT-02", "operator_notes": "光模块正常，是光纤弯折"}
    """
    result = case_recycle_skill.invoke(request.dict())
    return result
```

### 5.3 Skill 工具接口 (供其他 Agent 调用)

```python
@app.post("/api/v1/tools/causal_chain")
async def tool_causal_chain(params: CausalChainInput):
    return causal_chain_skill.invoke(params.dict())

@app.post("/api/v1/tools/case_retrieval")
async def tool_case_retrieval(params: CaseRetrievalInput):
    return case_retrieval_skill.invoke(params.dict())
```

---

## 6. 数据模型 (Neo4j Schema)

### 6.1 节点标签
- `AlarmNode`: 告警节点 (设备上的具体告警实例)
  - 属性: `node_id`, `alarm_code`, `timestamp`, `severity`, `device_type`, `location`
- `Device`: 设备节点 (OLT/ONU/分光器等)
  - 属性: `device_id`, `type`, `region`, `topology_info`
- `Case`: 案例节点 (正负样本都使用此标签，通过 `type` 属性区分)
  - 属性: `case_id`, `type` ("positive"/"negative"/"false_positive"), `compressed_alarms`, `embedding`, `created_at`

### 6.2 关系类型
- `CAUSES`: 告警因果关系 (AlarmNode -> AlarmNode)
  - 属性: `confidence`, `mechanism` ("光功率衰减", "时钟失步"等)
- `BELONGS_TO`: 告警属于设备 (AlarmNode -> Device)
- `VALIDATES`: 成功案例验证因果链 (Case -> AlarmNode)
  - 属性: `weight` (累积权重)
- `PREDICTED_INCORRECTLY`: 失败案例标记误判 (Case -> AlarmNode)
- `ROOT_CAUSE_IS`: 案例指向真实根因 (Case -> AlarmNode/Device)
- `SIMILAR_TO`: 案例间相似关系 (可选，用于图聚类)

### 6.3 索引
- Vector Index: `case_vector_index` (Case.embedding)
- 全文索引: `alarm_text_index` (用于告警文本检索)

---

## 7. 关键实现注意事项

### 7.1 性能优化
- **并行限制**: `candidate_nodes` 限制为 Top 5-8，避免 LLM 调用爆炸
- **缓存**: 
  - Redis 缓存设备拓扑关系 (TTL: 1小时，拓扑变化低频)
  - 缓存高频因果链查询结果 (Memoization)
- **异步**: 案例回收默认异步 (Celery)，避免阻塞主链路

### 7.2 容错处理
- **图遍历超时**: 单个 `CausalChainSkill` 设置 5s 超时，超时返回空路径但不阻断其他分枝
- **LLM 解析失败**: `aggregate` 节点对 JSON 解析失败时，使用 Retry + 更严格的 Prompt
- **Neo4j 连接**: 使用连接池，并配置故障转移 (如果部署集群)

### 7.3 可观测性
- **LangSmith 追踪**: 记录每个 LATS 分枝的决策路径（用于后续分析为什么选某条路径）
- **Metrics**: 
  - 定位准确率 (通过回收数据统计)
  - 各 Skill 延迟 P99
  - 图遍历深度分布

---

## 8. 目录结构建议

```
optical-fault-agent/
├── app/
│   ├── __init__.py
│   ├── main.py                 # FastAPI 入口
│   ├── graph/                  # LangGraph 状态机
│   │   ├── __init__.py
│   │   ├── state.py            # FaultLocationState 定义
│   │   ├── nodes.py            # 各节点实现 (compress, select, aggregate)
│   │   └── builder.py          # Graph 构建
│   ├── skills/                 # 三个核心 Skill
│   │   ├── __init__.py
│   │   ├── causal_chain.py     # CausalChainSkill
│   │   ├── case_retrieval.py   # CaseRetrievalSkill
│   │   └── case_recycle.py     # CaseRecycleSkill
│   ├── models/                 # Pydantic Schema
│   │   ├── input.py
│   │   └── output.py
│   ├── services/               # 底层服务
│   │   ├── neo4j_client.py     # Neo4j 连接与查询
│   │   ├── redis_cache.py      # Redis 操作
│   │   └── embedding.py        # 向量模型封装
│   └── config.py               # 配置管理
├── workers/                    # Celery 异步任务
│   └── recycle_worker.py       # 案例回收异步任务
├── tests/
│   ├── test_skills.py
│   └── test_integration.py
├── requirements.txt
└── README.md
```

---

## 9. 开发 checklist

- [ ] 实现 `CausalChainSkill` 的 Cypher 查询与时序校验逻辑
- [ ] 实现 `CaseRetrievalSkill` 的向量索引查询
- [ ] 实现 `CaseRecycleSkill` 的正负样本存储策略（区分关系类型）
- [ ] 构建 LangGraph 状态机，确保 `parallel_causal_search` 与 `vector_search` 并行执行
- [ ] 实现 `aggregate` 节点的 Prompt 工程（无评分机制下的决策逻辑）
- [ ] 集成 Redis 缓存（Session 存储与拓扑缓存）
- [ ] 暴露 FastAPI 接口（定位 + 回收）
- [ ] 编写 Neo4j Schema 初始化脚本 (Cypher)
- [ ] 单元测试：模拟多种故障场景（单根因、多候选、时序异常等）

我继续补充 **可直接落地的代码实现细节、Prompt 模板、测试策略与部署配置**。

---

## 10. 核心 Prompt 模板（生产级）

### 10.1 告警压缩 Prompt
```python
ALARM_COMPRESSION_PROMPT = """You are an optical network alarm preprocessing expert. 
Analyze the following raw alarm list and compress it into a structured summary.

Raw Alarms:
{raw_alarms_json}

Compression Rules:
1. Group alarms by device proximity (same OLT port/OLT/region)
2. Merge alarms within 5-minute windows into single events
3. Identify the earliest alarm in each group as potential root cause indicator
4. Preserve Critical/Major alarms, compress Minor warnings if redundant

Output strictly in JSON format:
{{
    "compressed_events": [
        {{
            "device_id": "string",
            "primary_alarm": "alarm_code",
            "secondary_alarms": ["list"],
            "timestamp_range": ["start", "end"],
            "severity": "Critical/Major/Minor",
            "location_hint": "brief topology location"
        }}
    ],
    "time_window": {{"start": "ISO8601", "end": "ISO8601"}},
    "total_devices_affected": int
}}

Requirements:
- Only output JSON, no markdown code blocks
- Ensure temporal order is preserved
- Flag any temporal anomalies (future timestamps, out-of-sequence propagation)
"""
```

### 10.2 聚合决策 Prompt（关键，无评分机制版）
```python
ROOT_CAUSE_AGGREGATION_PROMPT = """You are a senior optical network diagnostician. 
Determine the root cause based on graph traversal results and historical cases.

## Compressed Alarm Context
{compressed_alarm_summary}

## Candidate Paths (from Graph Traversal)
{branch_details}

Note for each branch:
- Topology Valid: Indicates if the causal path is physically reachable in network topology
- Temporal Score: 0.0-1.0 indicating if root cause timestamp precedes derived alarms
- Path Depth: Number of hops in causal chain

## Historical Similar Cases (from Vector Retrieval)
{similar_cases}

Decision Guidelines:
1. Priority 1: Branches with topology_valid=true AND temporal_score > 0.8
2. Priority 2: If historical cases match a candidate root cause, increase confidence
3. Priority 3: Prefer shorter causal chains (Occam's razor) unless historical evidence supports longer path
4. If multiple candidates have similar confidence, provide top 2 with investigation priority

Output Format:
```json
{{
    "root_cause": {{
        "device_id": "exact_device_id",
        "alarm_code": "specific_alarm",
        "confidence": "high/medium/low",
        "reasoning_chain": "step-by-step explanation citing branch_id or case_id",
        "investigation_priority": 1
    }},
    "alternative_cause": {{
        "device_id": "...",
        "confidence": "medium/low",
        "reasoning": "..."
    }},
    "recommended_actions": [
        "Check optical power level at {device_id}",
        "Verify fiber connection between X and Y"
    ],
    "risk_factors": ["potential_false_positive_reasons"]
}}
```

Critical Constraints:
- root_cause.device_id MUST be one of the candidates provided
- If temporal_score < 0.5 for all branches, set confidence to "low" and request manual review
- Never hallucinate device IDs not present in candidate list
"""
```

### 10.3 反思/验证 Prompt（用于边界情况）
```python
TEMPORAL_VALIDATION_PROMPT = """Validate the temporal consistency of this causal chain:

Path: {causal_path_json}

Physics Check:
1. Calculate expected propagation delay based on fiber distance between consecutive nodes
2. Compare with actual timestamp differences
3. Flag if timestamp difference is negative (effect before cause) or physically impossible (>speed of light)

Return:
{{
    "is_valid": bool,
    "temporal_score": 0.0-1.0,
    "anomalies": ["description of temporal violations"],
    "physics_compliant": bool
}}
```
```

---

## 11. 关键代码实现（可直接使用）

### 11.1 Neo4j 连接与向量索引初始化
```python
# services/neo4j_client.py
from neo4j import GraphDatabase
from neo4j.exceptions import Neo4jError

class Neo4jManager:
    def __init__(self, uri, user, password):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))
        
    def init_schema(self):
        """初始化知识图谱Schema和向量索引"""
        with self.driver.session() as session:
            # 创建约束
            session.run("""
                CREATE CONSTRAINT alarm_node_id IF NOT EXISTS
                FOR (n:AlarmNode) REQUIRE n.node_id IS UNIQUE
            """)
            
            session.run("""
                CREATE CONSTRAINT case_id IF NOT EXISTS
                FOR (c:Case) REQUIRE c.case_id IS UNIQUE
            """)
            
            # 创建向量索引（Case节点的embedding字段）
            try:
                session.run("""
                    CREATE VECTOR INDEX case_vector_index IF NOT EXISTS
                    FOR (c:Case) ON (c.embedding)
                    OPTIONS {indexConfig: {
                        `vector.dimensions`: 1024,
                        `vector.similarity_function`: 'cosine'
                    }}
                """)
            except Neo4jError as e:
                print(f"Vector index may already exist: {e}")
            
            # 创建全文索引用于告警文本检索
            session.run("""
                CREATE FULLTEXT INDEX alarm_text_index IF NOT EXISTS
                FOR (n:AlarmNode) ON EACH [n.alarm_code, n.description]
            """)
    
    def get_causal_chain(self, node_id, alarm_codes, time_start, time_end, max_depth=3):
        """获取因果链（CausalChainSkill核心实现）"""
        query = """
        MATCH path = (start:AlarmNode {node_id: $node_id})-[:CAUSES*1..$depth]->(root:AlarmNode)
        WHERE ALL(a IN nodes(path) 
              WHERE a.timestamp >= datetime($start) 
              AND a.timestamp <= datetime($end)
              AND a.alarm_code IN $codes)
        WITH path, nodes(path) as nodelist, relationships(path) as rels,
             [n IN nodes(path) | n.timestamp] as timestamps
        // 时序校验：确保时间递增
        WHERE ALL(i IN range(0, size(timestamps)-2) 
              WHERE timestamps[i] <= timestamps[i+1])
        RETURN [n IN nodelist | {
            node_id: n.node_id,
            alarm_code: n.alarm_code,
            timestamp: toString(n.timestamp),
            severity: n.severity,
            device_type: n.device_type
        }] as causal_path,
        size(path) as depth
        ORDER BY depth DESC
        LIMIT 5
        """
        
        with self.driver.session() as session:
            result = session.run(query, 
                               node_id=node_id,
                               depth=max_depth,
                               codes=alarm_codes,
                               start=time_start,
                               end=time_end)
            return [dict(record) for record in result]
    
    def vector_search_cases(self, embedding, top_k=5, filters=None):
        """向量相似度检索（CaseRetrievalSkill核心实现）"""
        # 基础查询
        base_query = """
        CALL db.index.vector.queryNodes('case_vector_index', $top_k, $embedding)
        YIELD node, score
        WHERE score > 0.75
        """
        
        # 动态添加过滤条件
        params = {"embedding": embedding, "top_k": top_k}
        if filters:
            conditions = []
            if 'region' in filters:
                conditions.append("node.region = $region")
                params['region'] = filters['region']
            if 'device_type' in filters:
                conditions.append("node.device_type = $device_type")
                params['device_type'] = filters['device_type']
            if conditions:
                base_query += " AND " + " AND ".join(conditions)
        
        base_query += """
        RETURN node.case_id as case_id,
               node.root_cause as root_cause,
               node.description as description,
               node.feedback_type as feedback_type,
               score as similarity
        ORDER BY score DESC
        """
        
        with self.driver.session() as session:
            result = session.run(base_query, **params)
            return [dict(record) for record in result]
    
    def store_case(self, case_data, embedding):
        """存储案例（CaseRecycleSkill核心实现）"""
        query = """
        CREATE (c:Case {
            case_id: $case_id,
            type: $type,
            compressed_alarms: $compressed,
            root_cause: $root_cause,
            embedding: $embedding,
            created_at: datetime(),
            operator_notes: $notes,
            feedback_type: $feedback_type
        })
        WITH c
        // 关联到涉及的告警节点（如果存在）
        UNWIND $involved_nodes as node_id
        MATCH (n:AlarmNode {node_id: node_id})
        MERGE (c)-[:REFERENCES]->(n)
        """
        
        with self.driver.session() as session:
            session.run(query, **case_data, embedding=embedding)
```

### 11.2 LangGraph 并行分枝实现
```python
# graph/builder.py
from langgraph.graph import StateGraph, END
from langgraph.constants import Send
from typing import Annotated
from operator import add

class FaultLocationState(TypedDict):
    raw_alarms: Dict
    compressed_alarms: Dict
    candidate_nodes: List[Dict]
    causal_chains: Annotated[List[Dict], add]  # 关键：使用add实现列表合并
    similar_cases: List[Dict]
    root_cause: str
    reasoning: str
    confidence: str
    session_id: str

def build_agent(causal_skill, retrieval_skill):
    builder = StateGraph(FaultLocationState)
    
    # 节点注册
    builder.add_node("compress", lambda state: compress_alarms(state))
    builder.add_node("select_candidates", lambda state: select_candidates(state))
    builder.add_node("causal_skill", causal_skill)  # 直接绑定Skill
    builder.add_node("retrieval_skill", retrieval_skill)
    builder.add_node("aggregate", lambda state: aggregate_results(state))
    
    # 边定义
    builder.set_entry_point("compress")
    builder.add_edge("compress", "select_candidates")
    
    # 关键：并行边 - 从select_candidates分叉到两个skill
    def route_to_parallel(state):
        return [
            Send("causal_skill", {
                "candidate_node_id": node["id"],
                "alarm_codes": node["alarms"],
                "time_window": state["compressed_alarms"]["time_window"]
            })
            for node in state["candidate_nodes"]
        ] + [Send("retrieval_skill", {
            "compressed_alarm_text": state["compressed_alarms"]["summary_text"],
            "top_k": 5
        })]
    
    builder.add_conditional_edges("select_candidates", route_to_parallel)
    
    # 汇聚：两个skill都完成后才执行aggregate
    builder.add_edge(["causal_skill", "retrieval_skill"], "aggregate")
    builder.add_edge("aggregate", END)
    
    return builder.compile()

def compress_alarms(state):
    """告警压缩节点"""
    # 调用LLM或规则引擎压缩告警
    raw = state["raw_alarms"]
    # ... 压缩逻辑 ...
    return {
        "compressed_alarms": {
            "summary_text": "OLT-03 LOS affecting 5 ONUs",
            "time_window": (raw[0]["time"], raw[-1]["time"]),
            "events": [...]
        }
    }

def select_candidates(state):
    """候选节点选择"""
    compressed = state["compressed_alarms"]
    # 基于严重级别和影响范围选择
    candidates = [
        {"id": "OLT-03", "alarms": ["LOS"], "severity": "Critical"},
        {"id": "SPLITTER-A1", "alarms": ["LOW_POWER"], "severity": "Major"}
    ]
    return {"candidate_nodes": candidates}

def aggregate_results(state):
    """聚合决策节点"""
    from langchain_openai import ChatOpenAI
    llm = ChatOpenAI(model="gpt-4", temperature=0)
    
    # 构造Prompt
    prompt = ROOT_CAUSE_AGGREGATION_PROMPT.format(
        compressed_alarm_summary=state["compressed_alarms"]["summary_text"],
        branch_details=json.dumps(state["causal_chains"], indent=2),
        similar_cases=json.dumps(state["similar_cases"], indent=2)
    )
    
    response = llm.invoke(prompt)
    result = json.loads(response.content)
    
    # 生成session_id并缓存到Redis
    import uuid
    from datetime import datetime
    session_id = f"loc_{datetime.now().strftime('%Y%m%d%H%M%S')}_{uuid.uuid4().hex[:6]}"
    
    # 缓存上下文（实际应注入Redis客户端）
    context = {
        "session_id": session_id,
        "compressed_alarms": state["compressed_alarms"],
        "root_cause": result["root_cause"]["device_id"],
        "reasoning": result["root_cause"]["reasoning_chain"],
        "involved_nodes": [c["causal_path"][0]["node_id"] for c in state["causal_chains"] if c["causal_path"]],
        "confidence": result["root_cause"]["confidence"]
    }
    # redis_client.setex(f"fault_location:{session_id}", 604800, json.dumps(context))  # 7天
    
    return {
        "root_cause": result["root_cause"]["device_id"],
        "reasoning": result["root_cause"]["reasoning_chain"],
        "confidence": result["root_cause"]["confidence"],
        "session_id": session_id
    }
```

### 11.3 CaseRecycleSkill 完整实现
```python
# skills/case_recycle.py
from pydantic import BaseModel, Field, validator
from typing import Literal, Optional, Dict, List
from langchain.tools import BaseTool
import redis
import json
from datetime import datetime
from neo4j import GraphDatabase

class CaseRecycleInput(BaseModel):
    session_id: Optional[str] = None
    context: Optional[Dict] = None
    feedback_type: Literal["success", "false_positive", "false_negative", "partial"]
    operator_notes: str = ""
    actual_root_cause: Optional[str] = None
    tags: List[str] = []
    
    @validator('actual_root_cause')
    def validate_actual_root(cls, v, values):
        if values.get('feedback_type') in ['false_negative', 'partial'] and not v:
            raise ValueError('actual_root_cause required for negative feedback')
        return v

class CaseRecycleSkill(BaseTool):
    name = "case_recycle"
    description = "Recycle fault location case to knowledge graph"
    args_schema = CaseRecycleInput
    
    def __init__(self, neo4j_uri, neo4j_auth, redis_host, redis_port, embedding_model):
        super().__init__()
        self.neo4j = GraphDatabase.driver(neo4j_uri, auth=neo4j_auth)
        self.redis = redis.Redis(host=redis_host, port=redis_port, db=0, decode_responses=True)
        self.embedding_model = embedding_model
    
    def _run(self, **kwargs):
        data = CaseRecycleInput(**kwargs)
        
        # 解析上下文
        if data.context:
            context = data.context
        elif data.session_id:
            cached = self.redis.get(f"fault_location:{data.session_id}")
            if not cached:
                return {"status": "failed", "message": "Session expired", "case_id": None}
            context = json.loads(cached)
        else:
            return {"status": "failed", "message": "Must provide session_id or context", "case_id": None}
        
        # 生成案例ID
        case_id = f"CASE_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{data.session_id or 'manual'}"
        
        # 生成embedding
        case_text = f"{context.get('compressed_alarms', {})} -> {context.get('root_cause')}"
        embedding = self.embedding_model.embed_query(case_text)
        
        # 构建存储参数
        store_data = {
            'case_id': case_id,
            'type': 'positive' if data.feedback_type == 'success' else 'negative',
            'compressed': json.dumps(context.get('compressed_alarms', {})),
            'root_cause': context.get('root_cause'),
            'feedback_type': data.feedback_type,
            'notes': data.operator_notes,
            'involved_nodes': context.get('involved_nodes', [])
        }
        
        # 执行Cypher（根据反馈类型选择不同策略）
        with self.neo4j.session() as session:
            if data.feedback_type == 'success':
                self._store_positive(session, store_data, embedding)
            else:
                self._store_negative(session, store_data, embedding, data.actual_root_cause)
            
            # 标记已归档
            if data.session_id:
                self.redis.delete(f"fault_location:{data.session_id}")
                self.redis.set(f"archived:{data.session_id}", case_id, ex=2592000)  # 30天
        
        return {
            "status": "stored",
            "case_id": case_id,
            "message": f"Case stored as {data.feedback_type}",
            "embedding_status": True
        }
    
    def _store_positive(self, session, data, embedding):
        query = """
        CREATE (c:Case:PositiveCase {
            case_id: $case_id,
            compressed_alarms: $compressed,
            root_cause: $root_cause,
            embedding: $embedding,
            created_at: datetime(),
            feedback_type: 'success'
        })
        WITH c
        UNWIND $involved_nodes as node_id
        MATCH (n:AlarmNode {node_id: node_id})
        MERGE (c)-[r:VALIDATES]->(n)
        ON CREATE SET r.weight = 1.0
        ON MATCH SET r.weight = r.weight + 0.1
        """
        session.run(query, **data, embedding=embedding)
    
    def _store_negative(self, session, data, embedding, actual_root):
        query = """
        CREATE (c:Case:NegativeCase {
            case_id: $case_id,
            compressed_alarms: $compressed,
            predicted_root_cause: $root_cause,
            actual_root_cause: $actual_root,
            embedding: $embedding,
            created_at: datetime(),
            feedback_type: $feedback_type
        })
        WITH c
        UNWIND $involved_nodes as node_id
        MATCH (n:AlarmNode {node_id: node_id})
        MERGE (c)-[:PREDICTED_INCORRECTLY]->(n)
        WITH c, $actual_root as ar
        CALL apoc.do.when(
            ar IS NOT NULL,
            'MATCH (real:AlarmNode {node_id: ar}) MERGE (c)-[:ACTUAL_ROOT_IS]->(real) RETURN real',
            'RETURN null',
            {c: c, ar: ar}
        ) YIELD value
        RETURN c
        """
        session.run(query, **data, embedding=embedding, actual_root=actual_root)
```

---

## 12. 测试策略

### 12.1 单元测试示例
```python
# tests/test_skills.py
import pytest
from unittest.mock import MagicMock, patch

def test_causal_chain_skill():
    # Mock Neo4j 返回预定义路径
    mock_driver = MagicMock()
    mock_session = MagicMock()
    mock_result = [
        {
            "causal_path": [
                {"node_id": "OLT-01", "alarm_code": "LOS", "timestamp": "2026-04-07T22:00:00", "severity": "Critical"},
                {"node_id": "ONU-05", "alarm_code": "LOS", "timestamp": "2026-04-07T22:00:15", "severity": "Major"}
            ],
            "depth": 1
        }
    ]
    mock_session.run.return_value = mock_result
    mock_driver.session.return_value.__enter__.return_value = mock_session
    
    skill = CausalChainSkill("bolt://localhost", ("neo4j", "pass"))
    skill.driver = mock_driver
    
    result = skill._run(
        candidate_node_id="OLT-01",
        alarm_codes=["LOS"],
        time_window=("2026-04-07T21:00:00", "2026-04-07T23:00:00")
    )
    
    assert result.topology_valid == True
    assert len(result.causal_path) == 2
    assert result.temporal_consistency_score > 0.8

def test_case_recycle_skill_session_resolution():
    # Mock Redis 返回测试数据
    mock_redis = MagicMock()
    mock_redis.get.return_value = json.dumps({
        "compressed_alarms": {"test": "data"},
        "root_cause": "OLT-01"
    })
    
    skill = CaseRecycleSkill("bolt://localhost", ("neo4j", "pass"), "localhost", 6379, MagicMock())
    skill.redis = mock_redis
    skill.neo4j = MagicMock()
    
    # 测试通过session_id解析
    result = skill._run(
        session_id="test_session_001",
        feedback_type="success"
    )
    
    assert result["status"] == "stored"
    mock_redis.get.assert_called_with("fault_location:test_session_001")
```

### 12.2 集成测试场景
1. **单根因场景**: 输入单一OLT LOS告警，验证能否正确识别根因
2. **级联故障场景**: OLT故障导致多个ONU告警，验证能否穿透到OLT层
3. **时序异常场景**: 插入时间倒置的告警（模拟时钟不同步），验证时序校验能否捕获
4. **相似案例匹配**: 构造与历史案例90%相似的输入，验证检索能否召回对应案例
5. **边界情况**: 空告警列表、超长时间窗口、不存在的设备ID

---

## 13. 部署与监控配置

### 13.1 Docker Compose 示例
```yaml
version: '3.8'
services:
  agent-api:
    build: .
    ports:
      - "8000:8000"
    environment:
      - NEO4J_URI=bolt://neo4j:7687
      - REDIS_HOST=redis
      - OPENAI_API_KEY=${OPENAI_API_KEY}
    depends_on:
      - neo4j
      - redis
  
  neo4j:
    image: neo4j:5.15-enterprise
    environment:
      - NEO4J_AUTH=neo4j/password
      - NEO4J_PLUGINS=["apoc", "gds"]  # 需要APOC和GDS插件
      - NEO4J_ACCEPT_LICENSE_AGREEMENT=yes
    volumes:
      - neo4j_data:/data
      - neo4j_logs:/logs
  
  redis:
    image: redis:7-alpine
    volumes:
      - redis_data:/data
  
  celery-worker:
    build: .
    command: celery -A workers.recycle_worker worker --loglevel=info
    environment:
      - NEO4J_URI=bolt://neo4j:7687
      - REDIS_HOST=redis

volumes:
  neo4j_data:
  neo4j_logs:
  redis_data:
```

### 13.2 关键监控指标 (Prometheus)
```python
# 在Skill中集成Prometheus客户端
from prometheus_client import Counter, Histogram, Gauge

# 定义指标
LATENCY_HISTOGRAM = Histogram(
    'fault_location_latency_seconds', 
    'End-to-end latency',
    buckets=[1, 5, 10, 30, 60]
)
BRANCH_SUCCESS_RATE = Gauge(
    'causal_branch_success_rate',
    'Rate of successful graph traversals',
    ['candidate_node']
)
CASE_RECYCLE_COUNTER = Counter(
    'case_recycle_total',
    'Total cases recycled',
    ['feedback_type']  # success, false_negative, etc.
)

# 在代码中使用
def aggregate_results(state):
    with LATENCY_HISTOGRAM.time():
        # ... 原有逻辑 ...
        pass
```

### 13.3 日志规范
```python
import structlog

logger = structlog.get_logger()

# 在关键节点记录结构化日志
def aggregate_results(state):
    logger.info(
        "starting_aggregation",
        session_id=state.get("session_id"),
        candidate_count=len(state["candidate_nodes"]),
        chain_count=len(state["causal_chains"])
    )
    # ... 逻辑 ...
    logger.info(
        "aggregation_complete",
        root_cause=result["root_cause"],
        confidence=result["confidence"],
        reasoning_length=len(result["reasoning"])
    )
```

---

## 14. 后续演进路线图

| 阶段 | 功能 | 技术方案 |
|------|------|---------|
| **V1.0** (当前) | 基础LATS + 人工回收 | 当前设计 |
| **V1.1** | 半自动回收 | 高置信度(`confidence=high`)案例自动回收，低置信度走人工审核 |
| **V1.2** | 引入简单评分 | 在`aggregate`前增加`evaluate_branches`节点，基于时序+拓扑打分 |
| **V2.0** | 多轮LATS | 若首轮置信度低，自动扩展搜索深度(max_depth=3→5)或增加候选节点 |
| **V2.1** | 对比学习 | 利用`Case:NegativeCase`训练判别模型，优化`aggregate`决策 |

---

## 15. 快速启动 Checklist (Final)

- [ ] **环境准备**: Neo4j 5.x + APOC插件启用，Redis 7.x，Python 3.10+
- [ ] **Schema初始化**: 运行 `Neo4jManager.init_schema()` 创建索引和约束
- [ ] **向量模型准备**: 下载 `BAAI/bge-large-zh` 或配置 OpenAI Embedding
- [ ] **配置文件**: 创建 `.env` 文件包含所有连接字符串和API密钥
- [ ] **Skill单元测试**: 确保3个Skill在Mock环境下通过测试
- [ ] **图数据导入**: 导入初始告警因果链数据（至少包含常见的LOS、LOW_OPTICAL等因果边）
- [ ] **案例库预热**: 通过批量导入脚本插入100-500个历史案例（使用`CaseRecycleSkill`的`context`模式）
- [ ] **API启动**: `uvicorn app.main:app --host 0.0.0.0 --port 8000`
- [ ] **首通测试**: 发送测试告警，验证完整流程: 压缩→分枝→聚合→返回session_id→人工回收

**关键风险点**:
1. **Neo4j向量索引维度不匹配**: 确保embedding模型输出维度(1024)与索引定义一致
2. **时区问题**: 告警时间戳统一使用UTC或明确时区，避免夏令时问题
3. **Redis内存**: 若7天缓存期过长，可调整为48小时或增加LRU策略

---

至此，**Optical-Fault-LATS Agent** 的完整开发规范已覆盖架构设计、Skill实现、Prompt工程、代码细节、测试策略与部署配置。可直接作为Coding Agent的输入文档进行工程实现。