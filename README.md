# optiRCAgent - 光网络故障根因定位 Agent

基于 LATS (Language Agent Tree Search) 模式的光网络故障根因定位系统。

## 核心特性

- **分枝探索**：对候选故障节点并行执行因果链推理（ReAct + 图遍历）
- **双源检索**：结合图知识库遍历（结构化因果）+ 向量相似度（历史案例）
- **Skill 化架构**：图遍历、案例检索、案例回收封装为独立可复用 Skills
- **人工闭环**：案例回收通过独立 API 人工触发，不入主流程

## 技术栈

- **LangGraph**: 编排 LATS 流程
- **Neo4j 5.x**: 图数据库 + 向量索引
- **FastAPI**: RESTful API 服务
- **Redis**: Session 缓存（7天）
- **SentenceTransformers**: 向量嵌入（BAAI/bge-large-zh）
- **OpenAI**: LLM 用于告警压缩和聚合决策

## 系统架构

```
┌─────────────────────────────────────────────────────────────┐
│                         API Layer                            │
│  POST /api/v1/faults/locate     POST /api/v1/cases/recycle  │
└─────────────────────────┬───────────────────────────────────┘
                          │
┌─────────────────────────▼───────────────────────────────────┐
│                    LangGraph StateMachine                    │
│                                                              │
│   compress → select_candidates → [parallel] → aggregate     │
│                                     │                        │
│                    ┌────────────────┼────────────────┐      │
│                    ▼                ▼                ▼      │
│              causal_skill    causal_skill    retrieval_skill│
│                  (Map)         (Map)            (Single)    │
└─────────────────────────────────────────────────────────────┘
                          │
┌─────────────────────────▼───────────────────────────────────┐
│                      Skill Layer                             │
│  ┌─────────────────┐ ┌─────────────────┐ ┌────────────────┐ │
│  │ CausalChainSkill │ │ CaseRetrievalSkill│ │ CaseRecycleSkill│ │
│  └────────┬────────┘ └────────┬────────┘ └────────┬───────┘ │
└───────────┼───────────────────┼───────────────────┼─────────┘
            │                   │                   │
┌───────────▼───────────────────▼───────────────────▼─────────┐
│                      Data Layer                              │
│         Neo4j (Graph + Vector)    Redis (Cache)             │
└─────────────────────────────────────────────────────────────┘
```

## 快速开始

### 1. 环境准备

```bash
# 克隆仓库
git clone <repository-url>
cd optiagent-kimi

# 创建虚拟环境
python -m venv venv
source venv/bin/activate  # Linux/Mac
# 或: venv\Scripts\activate  # Windows

# 安装依赖
pip install -r requirements.txt
```

### 2. 配置环境变量

```bash
cp .env.example .env
# 编辑 .env 文件，配置以下参数：
```

```env
# Neo4j Configuration
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=your-password

# Redis Configuration
REDIS_HOST=localhost
REDIS_PORT=6379

# OpenAI Configuration
OPENAI_API_KEY=sk-xxxxxxxxxxxxxxxx

# Embedding Model
EMBEDDING_MODEL=BAAI/bge-large-zh
```

### 3. 启动依赖服务

```bash
# 启动 Neo4j (Docker)
docker run -d \
  --name neo4j \
  -p 7474:7474 -p 7687:7687 \
  -e NEO4J_AUTH=neo4j/password \
  -e NEO4J_PLUGINS='["apoc"]' \
  neo4j:5.15-community

# 启动 Redis (Docker)
docker run -d \
  --name redis \
  -p 6379:6379 \
  redis:7-alpine
```

### 4. 初始化 Neo4j Schema

```bash
# 在 Neo4j Browser 中运行 scripts/init_neo4j_schema.cypher
# 或执行:
cat scripts/init_neo4j_schema.cypher | cypher-shell -u neo4j -p password
```

### 5. 启动服务

```bash
# 开发模式
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

# 生产模式
uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 4
```

## API 使用

### 故障定位

```bash
curl -X POST http://localhost:8000/api/v1/faults/locate \
  -H "Content-Type: application/json" \
  -d '{
    "alarms": [
      {
        "device_id": "OLT-01",
        "alarm_code": "LOS",
        "timestamp": "2026-04-08T10:00:00",
        "severity": "Critical",
        "device_type": "OLT"
      },
      {
        "device_id": "ONU-01",
        "alarm_code": "LOS",
        "timestamp": "2026-04-08T10:00:15",
        "severity": "Major",
        "device_type": "ONU"
      }
    ],
    "region": "North"
  }'
```

响应示例：

```json
{
  "root_cause": {
    "device_id": "OLT-01",
    "alarm_code": "LOS"
  },
  "confidence": "high",
  "reasoning": "Cascading LOS from OLT to ONUs, temporal consistency confirmed",
  "session_id": "loc_20260408103015_abc12345",
  "recommended_actions": [
    "Check optical power level at OLT-01",
    "Verify fiber connection between OLT-01 and upstream"
  ]
}
```

### 案例回收（人工反馈）

```bash
# 成功案例
curl -X POST http://localhost:8000/api/v1/cases/recycle \
  -H "Content-Type: application/json" \
  -d '{
    "session_id": "loc_20260408103015_abc12345",
    "feedback_type": "success",
    "operator_notes": "Prediction was correct, fiber cut at junction box"
  }'

# 失败案例（修正根因）
curl -X POST http://localhost:8000/api/v1/cases/recycle \
  -H "Content-Type: application/json" \
  -d '{
    "session_id": "loc_20260408103015_abc12345",
    "feedback_type": "false_negative",
    "actual_root_cause": "OLT-02",
    "operator_notes": "Actual issue was at OLT-02, not OLT-01"
  }'
```

### Skill 工具接口

```bash
# 因果链分析
curl -X POST http://localhost:8000/api/v1/tools/causal_chain \
  -H "Content-Type: application/json" \
  -d '{
    "candidate_node_id": "OLT-01",
    "alarm_codes": ["LOS"],
    "time_window": ["2026-04-08T09:00:00", "2026-04-08T11:00:00"],
    "max_depth": 3
  }'

# 案例检索
curl -X POST http://localhost:8000/api/v1/tools/case_retrieval \
  -H "Content-Type: application/json" \
  -d '{
    "compressed_alarm_text": "OLT-01 LOS affecting 5 ONUs",
    "top_k": 5,
    "filters": {"region": "North"}
  }'
```

## 运行测试

```bash
# 运行所有测试
pytest -v

# 运行特定测试文件
pytest tests/test_skills.py -v
pytest tests/test_integration.py -v

# 运行带覆盖率报告
pytest --cov=app --cov-report=html
```

## 项目结构

```
optiagent-kimi/
├── app/
│   ├── __init__.py
│   ├── main.py                 # FastAPI 入口
│   ├── config.py               # 配置管理
│   ├── api/
│   │   ├── __init__.py
│   │   └── routes.py           # API 路由
│   ├── graph/
│   │   ├── __init__.py
│   │   ├── state.py            # FaultLocationState 定义
│   │   ├── nodes.py            # 节点实现 (compress, select, aggregate)
│   │   └── builder.py          # LangGraph 构建
│   ├── skills/
│   │   ├── __init__.py
│   │   ├── causal_chain.py     # CausalChainSkill
│   │   ├── case_retrieval.py   # CaseRetrievalSkill
│   │   └── case_recycle.py     # CaseRecycleSkill
│   ├── models/
│   │   ├── __init__.py
│   │   ├── schemas.py          # Pydantic Schema
│   │   └── prompts.py          # Prompt 模板
│   └── services/
│       ├── __init__.py
│       ├── neo4j_client.py     # Neo4j 连接与查询
│       ├── redis_cache.py      # Redis 操作
│       └── embedding.py        # 向量模型封装
├── tests/
│   ├── __init__.py
│   ├── test_skills.py          # Skill 单元测试
│   └── test_integration.py     # 集成测试
├── scripts/
│   └── init_neo4j_schema.cypher  # Neo4j Schema 初始化
├── requirements.txt
├── .env.example
└── README.md
```

## LATS 状态机流程

```mermaid
graph TD
    Start([Start]) --> Compress[compress_alarms<br/>告警压缩]
    Compress --> Select[select_candidates<br/>候选节点选择]
    Select --> Parallel{并行分支}

    Parallel -->|Map| Causal1[causal_skill<br/>候选节点1因果分析]
    Parallel -->|Map| Causal2[causal_skill<br/>候选节点2因果分析]
    Parallel -->|Map| CausalN[causal_skill<br/>候选节点N因果分析]
    Parallel -->|Single| Retrieval[retrieval_skill<br/>历史案例检索]

    Causal1 --> Join[聚合结果]
    Causal2 --> Join
    CausalN --> Join
    Retrieval --> Join

    Join --> Aggregate[aggregate_results<br/>聚合决策]
    Aggregate --> Cache[(Redis<br/>Session缓存)]
    Aggregate --> End([返回根因定位结果])
```

## Neo4j 数据模型

### 节点标签

- **AlarmNode**: 告警节点 (设备上的具体告警实例)
  - 属性: `node_id`, `alarm_code`, `timestamp`, `severity`, `device_type`, `location`
- **Device**: 设备节点 (OLT/ONU/分光器等)
  - 属性: `device_id`, `type`, `region`, `topology_info`
- **Case**: 案例节点
  - 属性: `case_id`, `type`, `compressed_alarms`, `embedding`, `feedback_type`

### 关系类型

- **CAUSES**: 告警因果关系 (AlarmNode -> AlarmNode)
  - 属性: `confidence`, `mechanism`
- **BELONGS_TO**: 告警属于设备 (AlarmNode -> Device)
- **CONNECTS**: 设备拓扑连接 (Device -> Device)
  - 属性: `type`, `distance_km`
- **VALIDATES**: 成功案例验证因果链 (Case -> AlarmNode)
  - 属性: `weight`
- **PREDICTED_INCORRECTLY**: 失败案例标记误判 (Case -> AlarmNode)
- **ACTUAL_ROOT_IS**: 案例指向真实根因 (Case -> AlarmNode/Device)
- **REFERENCES**: 案例引用告警节点 (Case -> AlarmNode)

## 配置参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `MAX_CANDIDATE_NODES` | 8 | 最大候选节点数，避免分枝爆炸 |
| `CAUSAL_CHAIN_MAX_DEPTH` | 3 | 因果链最大遍历深度 |
| `CAUSAL_CHAIN_TIMEOUT` | 5 | 因果链查询超时（秒） |
| `CASE_SIMILARITY_THRESHOLD` | 0.75 | 案例相似度阈值 |
| `VECTOR_SEARCH_TOP_K` | 5 | 向量检索返回数量 |
| `SESSION_TTL_DAYS` | 7 | Session 缓存时间（天） |
| `TOPOLOGY_CACHE_TTL_HOURS` | 1 | 拓扑缓存时间（小时） |

## 开发路线图

| 版本 | 功能 | 状态 |
|------|------|------|
| **V1.0** | 基础 LATS + 人工回收 | ✅ 当前版本 |
| **V1.1** | 半自动回收（高置信度自动回收） | 🔄 计划中 |
| **V1.2** | 引入分支评分机制 | 📋 计划中 |
| **V2.0** | 多轮 LATS（置信度低时自动扩展） | 📋 计划中 |
| **V2.1** | 对比学习（利用负样本优化决策） | 📋 计划中 |

## 许可证

MIT License

## 贡献

欢迎提交 Issue 和 Pull Request。

## 联系方式

如有问题，请通过 GitHub Issues 联系。
