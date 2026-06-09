# AI Memory 2.0 技术文档（RAG + Kuzu + LanceDB）

版本：当前代码实现

面向：产品经理 / 测试

> 说明：本文描述的是“当前代码实现已具备的能力与链路设计”，即功能在代码层已落地并可被调用。上线效果取决于模型服务与环境资源（如 8081 嵌入服务是否稳定）。

---

## 0. 项目架构与脚本分布

### 0.1 分层说明
- **apps/**：启动器/客户端/Win Agent 等前端与控制入口
- **core/**：核心后端与通用模块（API / RAG / Kuzu / LanceDB / LLM / 工具）
- **pipelines/**：数据清洗与微调管线（memory_dataprocess 版本）
- **tools/**：LoRA 与工具脚本（mount_lora / merge_tools）
- **scripts/**：打包与启动脚本（PowerShell）

### 0.2 目录结构
```
apps/
  launcher/edge_agent_main.py      # 启动器入口，负责拉起 LLM/Embedding/Qt
  qt_client/                       # Qt 客户端 UI
  win_agent/                       # Windows 端 Agent
core/
  src/                             # 核心后端：FastAPI + LangGraph + Kuzu + LanceDB
pipelines/
  memory_dataprocess(6)/...        # 数据清洗与微调管线
  memory_dataprocess(4)/...        # 旧版管线
tools/
  mount_lora/                      # LoRA 存放与 active_lora.txt
  merge_tools/                     # 合并/转换工具
scripts/
  build_exe.ps1                    # PyInstaller 打包
  start_llama_and_server.ps1       # 启动 llama + backend
  release_package.ps1              # 发布打包
```

### 0.3 入口与调用
- **启动器**：`apps/launcher/edge_agent_main.py`
  - 负责拉起 8080/8081/8082/8003 并启动 Qt 客户端
- **后端**：`core/src/server.py`
  - FastAPI 作为 API 入口，负责 chat/upload/graph 等能力
- **Qt 客户端**：`apps/qt_client/main.py`
  - UI/路由/用户操作与接口调用
- **打包脚本**：`scripts/build_exe.ps1`（根目录 `build_exe.ps1` 为兼容入口）
- **启动脚本**：`scripts/start_llama_and_server.ps1`（根目录 `start_llama_and_server.ps1` 为兼容入口）
- **发布脚本**：`scripts/release_package.ps1`（根目录 `release_package.ps1` 为兼容入口）

### 0.4 兼容入口与路径说明
- 兼容入口：`edge_agent_main.py` / `build_exe.ps1` / `start_llama_and_server.ps1` / `release_package.ps1` / `win_agent.py` 仍可使用
- Python 包 `src` 通过根目录 `src/__init__.py` 映射到 `core/src`

项目已按标准结构重排：core/（核心逻辑与后端）、apps/（客户端/启动器）、pipelines（数据清洗管线）、tools（LoRA 与工具脚本）、scripts（打包与启动脚本）。

---

## 1. 总体能力边界

系统由三层记忆/检索能力构成：

1) **Kuzu 图谱记忆**：存长期结构化事实（实体/事件/断言/偏好/证据/治理）。
2) **LanceDB 向量库**：存文件类内容的切块向量（RAG 检索）。
3) **Ephemeral 临时上下文**：上传文件后的即时解析结果（保证“无延迟回答”）。

**业务能力结论**：
- 可以存**用户聊天记忆**（Kuzu）
- 可以存**文件/图片内容**（LanceDB + Ephemeral）
- 可以做**多跳图谱检索**（Kuzu）
- 可以做**语义向量检索**（LanceDB）
- 支持**更新/冲突/遗忘**（Kuzu）
- 支持**同名文件更新与去重**（LanceDB）
- 文件图谱分类由 **LLM 统一处理**（规则分类已禁用）
- 隐私分级测试阶段默认 **强制 normal**（`EDGE_AGENT_PRIVACY_FORCE_NORMAL=true`）

---

## 2. 运行架构与端口

### 2.1 进程与端口
- **API 服务**：FastAPI/uvicorn，默认 `8003`
- **LLM 服务**：llama-server，默认 `8080`（Qwen3VL-4B-Instruct）
- **Embedding 服务**：llama-server，默认 `8081`（bge-small-zh-v1.5）
- **LoRA 草稿服务**：llama-server，默认 `8082`（仅用于 LoRA draft/热切换）
- **QT 客户端**：调用 `/upload`、`/chat`、`/graph` 等接口

### 2.2 模型与目录约定（可配置）
- 模型默认从 `models/` 读取：  
  `Qwen3VL-4B-Instruct-Q8_0.gguf`、`mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf`、`bge-small-zh-v1.5-q4_k_m.gguf`
- llama-server 默认从 `_internal/llama-b7342-bin-win-cuda-12.4-x64` 或同级目录查找
- LoRA 文件默认在 `tools/mount_lora/lora_GGUF`，`tools/mount_lora/active_lora.txt` 指定当前 LoRA
- 可通过环境变量覆盖路径：`LLAMA_MODEL_PATH` / `LLAMA_MMPROJ_PATH` / `EMBED_MODEL_PATH` / `LLAMA_SERVER_DIR`

### 2.3 GPU 与兼容
- 启动时检测 GPU（`nvcuda.dll` / `nvidia-smi`），CUDA 依赖缺失则回退 CPU
- CUDA 运行需 `ggml-cuda.dll` 与 `cudart64_12.dll / cublas64_12.dll / cublasLt64_12.dll` 同目录
- Embedding 服务默认 `--n-gpu-layers 0`，以稳定性优先

### 2.4 启动与容错
- 启动时可自动清理占用端口（`EDGE_AGENT_FORCE_KILL_PORTS=true`）
- 端口自动重启：`8080/8081/8003` 未就绪会由 watchdog 拉起  
  可用 `LLM_WATCHDOG_ENABLE` / `EMB_WATCHDOG_*` / `API_WATCHDOG_ENABLE` 控制

---

## 3. RAG 可以存哪些内容

### 3.1 文件类内容（LanceDB）
来源：`core/src/workers/ingest_worker.py` + `core/src/rag/retriever.py`

**支持格式**：
- 文档：`.docx .pdf .txt .csv .xls .xlsx .pptx`
- 图片：`.jpg .jpeg .png .webp .bmp .tif .tiff`

**存储内容**：
- 文件被解析成文本（图片由 VLM OCR/理解）
- 文本切块（chunk）
- 每个 chunk 生成向量并写入 LanceDB

**LanceDB 字段（每条 chunk）**：
- `doc_id`：文件的唯一标识
- `source`：原始文件名/路径（规范化后用于更新判断）
- `source_type`：文件类型（pdf/docx/pptx/image...）
- `title`：标题
- `created_at`：创建时间
- `pos`：chunk 序号
- `chunk_hash`：chunk 去重哈希

### 3.2 聊天记忆内容（Kuzu）
来源：`core/src/nodes/memory_write.py` + `core/src/memory/kuzu_ingest.py`

**可存内容类型**：
- 实体（人/地点/组织/项目/概念/物品）
- 事件（会议/计划/纠正/行程等）
- 断言（事实/偏好/关系/约束）
- 证据来源（Source + EvidenceSpan）
- 治理相关（ForgetRequest/RewriteJob/Policy 等）

**存储策略**：
- 只保存“稳定事实/偏好/关系/事件结论”
- 所有长期记忆必须链接证据
- 断言永不原地覆盖，更新走 REPLACES

---

## 4. 写入链路（怎么存，为什么不延迟）

### 4.1 文件上传链路（无延迟体验核心）

**入口**：`/upload`（`core/src/server.py`）

**流程**：
1) 上传文件立即解析并生成 **ephemeral_context**
2) 同时创建后台 ingest job（异步）
3) ingest_worker 完成向量化并写入 LanceDB
4) 完成后可长期检索

### 4.2 QT 业务流程（用户视角）

**入口**：QT 客户端（EdgeMemory Memory）

**核心按钮/动作**：
1) 附件上传：将文件/图片加入队列
2) 发送问题：带着“已解析内容”进入 RAG 回答
3) 新对话：清空当前会话临时上下文
4) 深度思考：切换是否启用 RAG/外部上下文（由后端开关）

**文件上传后的实际链路**：
- QT 将文件发给后端 `/upload`
- 后端做“即时解析”（ephemeral_context），保证可立刻回答
- 同时异步把文件送进 ingest_worker 做长期入库
- UI 通过 `/upload_status/{job_id}` 轮询显示“解析中/完成/失败”

**图谱界面**：
- 记忆图谱页面读取 Kuzu 数据（用户实体、事件、断言等）
- 文件图谱页面读取 LanceDB 元信息（doc_id/source/title 等）

### 4.3 聊天记忆写入链路（Kuzu）

**入口**：`memory_write` 节点（`core/src/nodes/memory_write.py`）

**流程**：
1) LLM 抽取候选（`extract_candidates`）
2) Kuzu 查候选对齐（`build_candidate_context`）
3) LLM 二阶段决策（`resolve_candidates`）
4) 写入 Kuzu（entities/events/assertions/source/evidence）

--- 

## 5. 进程与异步/同步说明

**同步路径（用户无延迟体验）**：
- 文件上传后，立即产生 ephemeral_context，直接注入当前对话
- 适合“这个文件是什么/这张图片说了什么”这种即时问题

**异步路径（长期可检索）**：
- ingest_worker 在后台解析、分块、向量化
- 写入 LanceDB 后，后续 RAG 才能长期命中

**为什么需要异步**：
- 向量化成本高，模型服务可能慢或不稳定
- 用异步方式保证 UI 不被阻塞

---

## 6. RAG 延迟与一致性说明

**延迟来源**：
1) 向量服务（8081）冷启动或忙碌
2) 文档分块与 embedding 生成耗时
3) 检索与重排流程本身开销

**如何保证“无延迟体验”**：
- 先走 ephemeral_context（即时解析结果）
- 后台异步入库后再走 LanceDB 长期检索

**一致性策略**：
- 立即回答：基于 ephemeral_context
- 稍后检索：基于 LanceDB + Kuzu
- 如果 embedding 失败，日志会提示并进入重试队列

**无延迟的原因**：
- 即使 LanceDB 向量索引尚未完成，系统也可以直接从 ephemeral_context 回复用户（“刚上传文件讲什么”）。

**注意**：
- 如果嵌入服务 8081 繁忙/启动慢，LanceDB 写入会重试，但不影响即时回答。

---

## 7. 检索链路（能检索到哪些内容）

### 7.1 RAG 检索来源
来源：`core/src/nodes/rag_retrieve.py`

**会融合三类检索结果**：
1) `session_uploads`（ephemeral_context）
2) `kuzu_memory`（图谱记忆）
3) `rag_kb`（LanceDB 向量库）

### 7.2 可检索的结果类型

**文件类**（来自 LanceDB/ephemeral）
- 文件内容摘要
- 相关段落（chunk）
- 关键词命中段落

**用户记忆类**（来自 Kuzu）
- 偏好（如“喜欢吃什么”）
- 事件（如“上次会议”）
- 事实（如“职业/生日/住址”）

---

## 8. Kuzu 图谱结构（字段概览）

### 8.1 节点表
来源：`core/src/memory/kuzu_memory.py`

- `users(user_id, created_at, default_privacy_level, policy_id)`
- `entities(entity_id, entity_type, name, aliases, canonical_key, description, salience, embedding, privacy_level, created_at, updated_at)`
- `events(event_id, start_ts, end_ts, summary, event_type, importance, embedding, status, privacy_level)`
- `assertions(assertion_id, predicate, object_kind, object_literal, confidence, importance, valid_from, valid_to, status, privacy_level, last_confirmed_at, assertion_key, dispute_status)`
- `sources(source_id, ts, source_type, snippet, session_id, hash, privacy_level)`
- `evidence_spans(span_id, start_offset, end_offset, quote_snippet, strength)`
- `preferences / goals / procedures / steps`
- `memory_policies / memory_buckets / forget_requests / rewrite_jobs / predicate_specs`

### 8.2 关系表

- 所有权：`owns_entity/owns_event/owns_assertion/...`
- 证据链：`event_evidenced_by`、`assertion_supported_*`、`assertion_derived_*`
- 断言演化：`assertion_replaces`、`assertion_conflicts`
- 实体关系：`entity_rels`

---

## 9. 更新与去重机制

### 9.1 Kuzu（聊天记忆）

**更新（Replace）**
- 新断言生成
- 旧断言 `status=deprecated` + `valid_to` 更新
- 记录 `assertion_replaces`

**冲突（Conflict）**
- 新断言与旧断言冲突时，标记 `assertion_conflicts`
- `dispute_status=unresolved`，供后续确认

**去重（Assertion Key）**
- `assertion_key = subject + predicate + object_kind + object_value`
- 由 predicate 的 cardinality 决定是否允许多条

### 9.2 LanceDB（文件向量库）

**默认模式**：`LANCE_UPDATE_MODE=exact`
- 同名文件上传 → 删除旧 doc_id → 写入新版本

**可配置模式**：
- `off/keep/keep_all/none`：不删除旧记录
- `fuzzy/similar`：模糊匹配文件名后删除旧版本

**去重粒度**：
- 以 `doc_id` 为主删除
- chunk 级有 `chunk_hash` 字段

---

## 10. 文件图谱分类（LLM）

来源：`core/src/server.py`（lance_graph_category）

- 规则分类已禁用，统一走 LLM 分类
- 预分类集合：技术研发 / 项目方案 / 会议纪要 / 合同法务 / 财务报销 / 学习课程 / 计划安排 / 个人生活 / 健康医疗 / 旅行出行 / 图片说明 / 证件资料 / 其他
- LLM 输出 `category`，无法判断时落入“其他”
- 分类结果用于文件图谱展示，不影响向量检索

开关：
- `LANCE_GRAPH_LLM_CLASSIFY=true/false`

---

## 11. 数据清洗与微调链路（memory_dataprocess）

来源：`core/src/workers/finetune_worker.py` + `core/src/tools/clean_pipeline.py`

**路径选择**：
- `edge_agent.yaml` 可配置 `memory_dataprocess_root`
- 默认优先 `pipelines/memory_dataprocess(6)/memory_dataprocess(5)`，缺失时回退 `pipelines/memory_dataprocess(4)`

**本地清洗流程**：
- 文档/图片/聊天 DB → 清洗/消歧/去重 → 产出训练 JSON
- 目前业务链路只接入“清洗与整理”，增广能力保留为可选脚本

**LoRA 回调**：
- 上传训练后回调产出 LoRA gguf
- LoRA 默认落地 `tools/mount_lora/lora_GGUF`，通过 `active_lora.txt` 热切换

---

## 12. “为什么会出现删除后还能检索到旧内容”

常见原因：
1) **旧版本没被删**（doc_id 不一致或文件名归一化失败）
2) **命中临时上下文**（ephemeral_context 仍在会话里）

解决方式：
- 检查检索结果 doc_id 是否为旧版本
- 清除 ephemeral_context（新对话时自动清）

---

## 13. 典型业务问题与可实现性

| 需求场景 | 是否可实现 | 依据 |
|---|---|---|
| “我喜欢吃什么？” | 是 | Kuzu Assertions（LIKES） |
| “上次会议内容？” | 是 | Kuzu Events + Assertions |
| “这份文件讲什么？” | 是 | Ephemeral + LanceDB |
| “去年上传的 PPT” | 是 | LanceDB + 时间/标题过滤 |
| “删除某条记忆” | 是 | ForgetRequest + 软删除 |

---
