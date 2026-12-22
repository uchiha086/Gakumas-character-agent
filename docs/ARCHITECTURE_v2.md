# 历史归档：v2.2 架构（当前契约见 [ARCHITECTURE.md](ARCHITECTURE.md)）

> 本版（v2.2）完成从 v2.1 → P4.5 → S1–S5 的全面同步与收口：正式纳入 `canon_story_rag`（455 话全量只读原作 RAG）、`relationship_retriever`（28 角色结构化关系与招牌梗）、`style_exemplar_rag`、`voice_guidance` + **真流式前缀缓存友好 Option B `voice_rewriter`**、`group_chat` 回复意愿门控、`output_bubbles` 拆条延迟；落地 S1–S4 契约与性能加固（句首普通方括号保真、硬预算兜底、跨重启单调 SSE ID、子句级 `memory_evidence` + 显式遗忘、Layer 2 `asyncio.gather` 并发、SQLite 读写连接分离 + `numpy` 矩阵乘 + 有界 LRU、领域去耦合 AST/Prompt 护栏），并以 **藤田琴音（7 文件全量包）+ 有村麻央（3 文件轻量包）** 双角色零改引擎完成 Phase 5 验证。
>
> 技术栈：**Python 3.12 + FastAPI + Pydantic v2 + SQLite (WAL/FTS5, 读写分离) + 每角色独立 `jieba.Tokenizer()` + `numpy` 矩阵检索 + 本地 `fastembed` (`BAAI/bge-small-zh-v1.5`) + DeepSeek API + React/Vite/TypeScript 调试台**。

---

## 1. 核心设计原则（v2.2）

1. **前缀冻结优先（Prefix Cache）**：Stage 1（`dialogue_generator`）与 Stage 2（`voice_rewriter`）的 Message 0 均严格保持**角色级静态冻结**；`rolling_summary` 置于 Message 1 并包在 `<untrusted_memory_data type="rolling_summary">` 内，仅在 Block Eviction 时更新；所有每轮动态字段（含 `director_cue`、`audience_cue`、`contrastive_examples`）一律下沉至末尾 `user` 消息。
2. **双阶段真流式 Option B（默认开启）+ 无损降级**：Stage 1 大脑完成事实、关系边界、记忆与安全草稿；Stage 2 纯演技改写器**边收边发真流式放行**（过 16 字缓冲门禁即刻 `yield`），合并记账 Stage 1 + Stage 2 的 `cache_metrics`，异常记录结构化日志与 `style_rewrite_error` 并无损回退 Stage 1。
3. **硬门禁确定性优先 & 契约诚实**：`streaming_gate` 仅剥离合法/畸形 `[expr:...]` 标签，保留 `[套餐A]` 等普通句首方括号；`context_orchestrator` 将 `fixed_tokens` 提出裁剪循环并设硬上限兜底（绝不动冻结 `rolling_summary`）；`Last-Event-ID` 使用毫秒时间戳缩放单调序号，重启不丢事件。
4. **并发与单写者安全**：同会话异步任务由 Per-Session 串行 FIFO 队列消化；文件库 SQLite 分离 WAL 只读连接 `_read_conn`（`PRAGMA query_only = ON`）与写连接 `_conn`；`_vec_cache` 与 `_locks` 使用有界 LRU（默认 `max_cached_sessions=256`）。
5. **证据可信与用户纠错闭环**：`memory_evidence.py` 采用子句级问句校验（放行「我最讨厌香菜了，你呢？」），允许合理属性归一化与多轮指代消解后的中文 `content`，并支持原文证据门控的显式遗忘（`forget_profile_keys` / `forget_memories`）。
6. **轻量 Replay 与双角色通用性**：`replay.py` 完整对齐 Option B Stage 2 重放；`check_architecture.py` 同时静态审计 `backend/engine/**` 与 `prompts/**`，杜绝具体角色 ID 或角色中文名硬编码。

---

## 2. 整体四层编排流程（v2.2）

```mermaid
flowchart TD
    U["用户输入 (User Turn)"] --> L1_G["Layer 1: Pre-Gate (长度/防注入正则)"]
    L1_G --> L1_T["Layer 1: Time-Delta Hook (衰减/跨天场景 -> 同步落盘)"]
    L1_T --> L1_W["Layer 1: Group ReplyWillingnessGate (仅 group 模式)"]
    L1_W --> L1_R["Layer 1: LaneRouter (规则 + 本地 fastembed ~15ms + 灰区 Router)"]

    L1_R --> L2_PAR["Layer 2 并行检索 (asyncio.gather, 复用 query_vector)"]
    L2_PAR --> L2_A["EpisodicRAG (FTS5 + numpy matvec + RRF)"]
    L2_PAR --> L2_B["CanonStoryRAG (455 话全量只读)"]
    L2_PAR --> L2_C["StyleExemplarRAG (动态口语范例)"]
    L2_PAR --> L2_D["VoiceGuidanceEngine (配置驱动受众档位 + 演技策略)"]
    L2_PAR --> L2_E["Lorebook + Relationships (28 角色结构化关系与招牌梗)"]

    L2_A & L2_B & L2_C & L2_D & L2_E --> L2_CTX["ContextOrchestrator (冻结前缀 + 硬上限裁剪)"]
    L2_CTX --> L3_S1["Layer 3B Stage 1: Brain Draft (hold_until_finish if two-stage)"]
    L3_S1 --> L3_S2["Layer 3C Stage 2: VoiceRewriter (真流式, 静态 Message 0, 合并 usage)"]
    L3_S2 --> L4_GATE["Layer 4: StreamingBufferGate (保真普通[...] / 16字缓冲 / message_replace)"]
    L4_GATE --> BUB["OutputBubbles 拆条延迟 -> SSE 推送 + 同步原子落盘"]

    BUB -.->|"Per-Session FIFO"| ASYNC["Layer 4: PostTurnAnalyzer (子句级证据 + 显式遗忘 + 状态滞回 + Block Eviction)"]
    ASYNC --> EVT["GET /api/sessions/{id}/events (epoch-ms 单调 Last-Event-ID)"]
```

---

## 3. 新增核心模块清单（相对 v2.1）

| 模块 | 路径 | 职责与隔离边界 |
| :--- | :--- | :--- |
| **CanonStoryRAG** | `backend/engine/layer2_context_rag/canon_retriever.py` + `backend/adapters/canon_store.py` | 455 话全量只读原作剧情检索（`min_sim=0.60 / lex_floor=0.53`，闲聊 FP 0/20）；99 话他人提及严格隔离 |
| **RelationshipRetriever** | `backend/engine/layer2_context_rag/relationship_retriever.py` | 28 角色结构化关系与否定边界、简繁/日文汉字归一化、ASCII 词边界、招牌台词/梗触发 |
| **StyleExemplarRAG** | `backend/engine/layer2_context_rag/style_retriever.py` + `backend/adapters/style_store.py` | `train`-only 动态口语语感范例检索，复用 Layer 1 `query_vector` |
| **VoiceGuidanceEngine** | `backend/engine/layer2_context_rag/voice_guidance.py` + `backend/adapters/voice_model_store.py` | 读取 `voice_model.json` 匹配 14 类演技策略与配置化 `match_speaker_keywords` / `match_relation_keywords`（零领域硬编码） |
| **VoiceRewriter (Option B)** | `backend/engine/layer3_agent_loop/voice_rewriter.py` + `prompts/voice_rewriter.md` | 真流式纯演技改写器，静态 Message 0 可缓存，合并 `cache_metrics`，无损回退 Stage 1 |
| **GroupChat & OutputBubbles** | `backend/engine/layer1_perception/reply_willingness.py` + `backend/engine/layer4_post_gate/bubble_splitter.py` | 多人群聊意愿门控/防刷屏冷却 + 输出层拆条气泡与拟人延迟 |

---

## 4. 存储、检索与并发关键升级（S2–S4）

- **SQLite 读写分离**：文件库模式下写连接 `_conn` 与只读连接 `_read_conn`（WAL + `PRAGMA query_only = ON`）物理隔离，读操作永不读取未提交中间态。
- **向量化与有界缓存**：`_load_vec_entries` 缓存 `(memories, float32 matrix (N, D))`；检索用 `mat @ q`，合并用 `mat @ mat.T`；`_vec_cache` 与 `_locks` 使用 `OrderedDict` LRU（上限 `256`）。
- **轻量多角色扩展**：框架支持仅包含 **3 个基础文件**（`character_card.json` / `lorebook.json` / `initial_state.json`）的轻量角色包（如 `characters/arimura_mao/`），无需强制备齐全部 7 份可选资产。

---

## 5. 评测与 Phase 6 流式 TTS 演进契约

- **评测体系（v2.2）**：`evals/datasets/blind/rag_corpus_blind.jsonl` 与 `rag_retrieval_blind.jsonl` 已重构为基于 76 话 `blind` 中文摘要的唯一查询 + 25 条无关闲聊；`evals/judge.py` 与 `evals/run_eval.py` 支持通过 `--judge-model` / `--judge-base-url` / `--judge-api-key-env` 或 `EVAL_JUDGE_*` 环境变量接入任意 OpenAI 兼容的非 DeepSeek 家族裁判模型。
- **Phase 6 流式 TTS 前置门禁路线**：音频一经播放不可撤回，因此 Phase 6 必须：
  1. 以**句级增量缓冲门禁**替代纯文本 `message_replace`（仅在整句通过 AI 腔/泄露/旁白终检后送入 TTS）；
  2. 将 `output_bubbles` 的整轮切分改为与句级门禁对齐的**增量发射队列**，保持 `expression` / 气泡文本 / 语音时间戳严格同步；
  3. 保持 Stage 2 `voice_rewriter` 的真流式特性，避免整轮阻塞拉长首音延迟（TTFA）。
