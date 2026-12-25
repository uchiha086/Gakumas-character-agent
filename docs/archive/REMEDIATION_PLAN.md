# 下一步整改方向与执行计划（评审提案稿）

> 状态：待评审提案。本文档不替代当前生效的 [DEVELOPMENT_PLAN.md](../DEVELOPMENT_PLAN.md)，也不改动线上代码。
> 建议在 R0 阶段评审通过后，将批准的部分合并回 `DEVELOPMENT_PLAN.md`，并同步修订 `ARCHITECTURE.md` 与 `AGENTS.md`（注意 `AGENTS.md` 必须 ≤100 行）。
> 时间估算口径：以 1 名熟悉本仓库的开发者（配合 AI 编码助手）为基准，单位“人日”为有效工程时间；在线评测与人工盲评的等待时间单列。

---

## 1. 总体方向：从“全功能平台叙事”收敛到“可证伪的单角色标杆”

### 1.1 北极星目标

用 4~6 周时间，把项目收敛为一句话可承诺的产品：

> **在本地单角色私聊场景下，角色能以稳定、自然、不强行拉回校园的口吻，围绕用户的现实话题长期聊天；用户偏好改口、纠正、遗忘、回滚和连续追发消息时不串味、不丢数据；以上能力由自动判失败的离线门禁和真正独立的留出集证明。**

群聊、实时联网、第二角色全资产链路，在这句话被证明之前，一律按**受控实验功能**管理，不再作为“已完成平台能力”对外宣称。

### 1.2 五条整改原则

1. **先正确性与证据，后语气与花样**：如果记忆归因、回滚一致性和评测判分本身不可信，继续调语气 prompt 是在流沙上盖楼。
2. **默认单次生成，砍掉不产生产值的复杂度**：删除前台 `<thought>` 依赖、同步 router LLM 和双阶段改写的默认位置；保留历史报告但冻结实验代码。
3. **配置与模板只留一个 Source of Truth（SSOT）**：代码不读的配置删掉，代码硬编码的参数收归配置，文档里不生效的模板段落删除或真正渲染。
4. **退出条件必须可自动判失败（exit code != 0）**：报告文字里的“诚实注释”不能抵消验收表里的“通过”标签。所有门禁必须带样本量、分母和统计口径。
5. **每个 L3 变更先写 Micro-Spec，每个线上/测试 OOC 缺陷先入库回归**：严格遵守仓库既有 L1/L2/L3 分级流，回滚前必备份 SQLite。

### 1.3 Non-Goals（整改期内明确不做的事）

- 不做公网多租户、公网鉴权计费、分布式数据库、Qdrant/pgvector 或 Kubernetes（本地 SQLite + numpy 在私聊场景足够）。
- 不做流式 TTS、实时语音通话、复杂 Agent 工具市场或写操作工具。
- 不追求把 455 话原作剧情塞进每一轮上下文；不为了缓存命中率而牺牲事实准确性。
- 在 G1（语气路线裁决门）通过前，不新增任何双阶段改写功能、风格 Judge prompt 或声纹策略维度。
- 在 G2（群聊 Go/No-Go 决策门）做出选择前，不接真实 QQ/OneBot 生产账号，只做本地模拟事件测试。

---

## 2. 整改后的目标运行架构（R1 + R3 完成后）

### 2.1 前台私聊主链路（目标态）

```text
HTTP POST /api/chat/stream (或 --factory 创建的 app)
  -> 会话锁/代次检查（同会话重叠请求：明确 409 或短排队，绝不静默丢流内消息）
  -> Layer 1 PreGate（窄化注入规则；超长输入显式拒绝，不静默截断）
  -> Time-Delta（时段、业务日期、轻量心情衰减同步落盘；不再触发生成通道切换）
  -> 检索意图判定（纯本地规则 + 词法命中，无前台 Router LLM，无提前 embed）
       ├─ 用户私有记忆检索条件：回忆意图 / 短词补充 / 近期纠正上下文
       ├─ Lorebook + Relationship：词法/别名命中（群聊复用意愿门结果）
       ├─ Canon 剧情：仅当作品/角色/剧情意图命中时启用（公开知识不受好感阶段锁）
       └─ Style exemplar（若 G1 裁决保留）：仅非寒暄聊天轮，top_k 收缩
  -> 如需向量：对最终 query 只做 1 次 embed_query（asyncio.to_thread）
  -> asyncio.gather 并行执行选中的本地检索（无联网车道时零外部网络等待）
  -> ContextOrchestrator.assemble（唯一 prompt 构建器；正确 token 预算与 XML 完整裁剪）
  -> Layer 3 单次流式生成（不输出 <thought>；模型/采样参数统一来自 YAML）
  -> Layer 4 StreamingBufferGate（首句缓冲规则检查；尾违规 message_replace）
  -> 原子 commit_turn（消息、同步状态、Trace 单事务提交）
  -> 后台 FIFO PostTurnAnalyzer + Block Eviction（带 source_turn 版本 CAS，LLM 在锁外）
```

### 2.2 关键语义收缩

| 旧概念 | 整改后定位 | 兼容策略 |
|---|---|---|
| `fast_path` vs `deep_inline` 生成车道 | 取消对 `<thought>` 与模型参数的差异，仅映射为内部检索档位 `retrieval_profile: lite/full` | `ExecutionPath` 枚举与历史 Trace 字段保留可读，新增轮默认写 `fast_path`（或保留字段名避免大面积 schema 破坏） |
| 灰区 `router_llm` 同步改写 | 前台默认禁用，删除 2s 阻塞路径；query 日期归一化保留纯规则实现 | `routing.router_llm_gray_zone_only` 废弃并在 schema 标 `deprecated`，代码不再发起该 LLM 调用 |
| `deep_tool` 有界工具环路 | 冻结为实验特性，不进默认验收与 prompt 预算 | `agent_loop.deep_tool_enabled` 保持 `false` 并加注释，若连续两个里程碑未启用，后续版本物理移除 |
| `next_turn_anchor`（OOC 纠偏锚点） | 改为精确轮次一次性语义（`for_turn == next_turn_idx`），过期立即作废；后台写入带 `source_turn` | DB 字段保留，新增 `anchor_expires_turn` 或复用 `next_turn_anchor_for_turn` 精确判断 |

---

## 3. 阶段总览与决策门

| 阶段 | 核心交付 | 工作量估算 | 里程碑 / 决策门 | 准入下一阶段条件 |
|---|---|---:|---|---|
| **R0 止血、环境对齐与基线冻结** | 主干与未提交 voice 实验隔离；修代理崩溃与导入副作用；gate 真实可信；清理死配置/死模板；撤回不实的验收口径 | 2.5~3.5 人日 | **G0：干净基线** | 当前终端无手动环境变量改动下 `python scripts/gate.py` 全绿；文档口径与代码一致 |
| **R1 前台减法、Prompt 单源与延迟治理** | 去 `<thought>` 与双生成车道差异；去前台 router LLM；单次 embed；意图门控检索；输入/输出上限分档；修复预算裁剪；Trace 延迟分解 | 4.5~6 人日 | — | 单测+离线门禁全绿；私聊非联网热缓存 TTFT P50/P95 达标；无动态注入对照组可运行 |
| **R2 语气路线裁决（实验）** | 4 个候选语气方案对比；匿名偏好盲评 + 跨家族辅助裁判 + 成本延迟对照 | 2~3 人日（不含盲评间隔） | **G1：单阶段 vs 双阶段终裁** | 按预先写死的胜率/延迟/token 规则选择唯一默认路线，落选链路冻结或归档 |
| **R3 记忆、好感与前后台一致性** | 知识解锁与好感解耦；画像容量与 canonical key 规范化；状态写入版本 CAS；anchor 过期；回滚反向重放；流中断一致性 | 6~8 人日 | — | 乱序/迟到后台压测 100% 过；不 drain 的 80 轮长聊全检查点过；回滚无混合态 |
| **R4 评测与真正留出集重建** | 旧 blind 标注为合库回归；新建独立 holdout；修 `run_v3`/`run_eval` 空跑与失败退出；真跨家族裁判；纳入 CI 门禁 | 5~7 人日 | **G2 前置：可信度量基线** | 故意注入一个已知 bug 时，新门禁全部能返回非零退出（变异测试验证） |
| **R5 群聊与 Bridge 治理** | 先做 G2 Go/No-Go；方案 A 降级收口 + Bridge 队列化；或方案 B 房间/发言人状态重构 | A: 2~3 人日 / B: 10~14 人日 | **G2：群聊路线 Go/No-Go** | 按所选方案兑现“跨人回滚/并发消息不丢”或“明确降级并如实声明” |
| **R6 联网与多角色对等收口** | 正规 Search API + 连接池复用 + 时区统一；第二角色参数化对等验收与 `MoodGear` 解耦 | 4~6 人日 | **G3：V3.5/V4.0 发布评审** | 联网 P95 单列达标；双角色各自承诺范围内指标全绿 |

建议顺序：**R0 -> R1 -> R2(G1) ->（R3 与 R4 前半并行）-> R4(G3 度量基线) -> G2 群聊决策 -> R5/R6**。

---

## 4. 各阶段详细任务与验收标准

### R0：止血、环境对齐与基线冻结（L1/L2 为主）

**目标**：先消除“本机跑不起来/跑红”和“文档说通过但测试没测”的状态。

#### R0-1 隔离未提交实验代码，锁定解释器

- 当前未提交的 `voice_rewriter.py`、`style_retriever.py`、`voice_guidance.py`、`orchestrator.py` 改动及新文件 `evals/voice_style_ab.py`、`backend/tests/test_voice_p0_p1.py`、`prompts/voice_style_judge.md`，整体切到独立分支 `experiment/voice-style-g1` 保存（先提交到该分支或打 patch 备份，**不要直接丢弃未提交工作**，因为 R2 裁决实验还要用其中的候选实现）。
- `master`/主工作分支回到 `3b376ea`（或当前 V3 已提交基线），后续 R0/R1 在干净分支（建议 `remediation/r0-baseline`）上进行。
- 统一 Python 解释器：仓库 `pyproject.toml` 声明 `requires-python = ">=3.10"`，但文档历史写 Python 3.12，本机 `python` 指向 3.10 而 `pytest.exe` 属于 3.12。选定 Python 3.12 作为唯一开发运行时（在 `.python-version` 或 README/AGENTS 中写明），重装依赖到同一个环境。

#### R0-2 修代理环境崩溃与 `create_app()` 导入副作用

涉及文件：`backend/adapters/deepseek_client.py`、`backend/app/main.py`、`scripts/gate.py`、`pyproject.toml`、`backend/tests/conftest.py`。

1. `DeepSeekLLMClient.__init__` 增加显式配置项 `llm_provider.trust_env: bool = true`（YAML 可调），并像 `web_search.py` 一样捕获 `httpx.InvalidURL`：
   - 优先方案：在创建 `DefaultAsyncHttpxClient` 前显式传入经过清洗的 mounts 或代理参数；若环境代理 URL/NO_PROXY 非法，记录一次 warning 并用 `trust_env=False` 构造 httpx client（保留调用方传入的自定义 `event_hooks`）。
   - 保证非法 `NO_PROXY` 下 `create_app(llm_client=...)` 和默认 `DeepSeekLLMClient` 都不崩溃。
2. 消除 `backend/app/main.py:593` 的导入即重副作用：
   - FastAPI/uvicorn 推荐改为工厂模式启动：`uvicorn backend.app.main:create_app --factory --workers 1`。
   - 若必须为兼容保留模块级 `app` 变量，至少做到导入时不实例化网络客户端连接池、不加载全量 jieba 词表（把这些移到 `lifespan` 或首次请求懒初始化），并让测试导入模块时不触发真实外部客户端构造。所有文档（`ARCHITECTURE.md`）启动命令同步改为 `--factory`（或保持一致的新命令）。
3. `main.py` 热重载逻辑（约 575 行 `_load_all_jieba_terms(assets, tokenizer)`）：热重载角色卡/lorebook 时应为受影响角色**新建 `jieba.Tokenizer()` 实例并替换**，而不是往旧实例里继续追加词（否则删掉的触发词仍残留在词典里）。
4. `scripts/gate.py`：
   - 所有工具改用 `[sys.executable, "-m", "ruff", ...]`、`mypy`、`pytest`；找不到模块直接 FAIL（默认 strict，去掉静默 SKIP 返回 0 的行为）。
   - `pyproject.toml` 的 `[tool.mypy].files` 补上 `"backend"`，使裸跑 `mypy` 与 gate 一致。
   - gate 增加“离线硬门禁 + 离线 RAG 评测”步骤（调用 `evals/run_eval.py --mode offline`，若本地 BGE 模型文件缺失则 FAIL 并提示预热下载命令，而不是 SKIP 放行；另提供 `--no-rag` 仅供改纯文档时使用）。

#### R0-3 收紧 AST 与角色去污染护栏

文件：`scripts/check_architecture.py`（同步更新其 `--self-test` 用例）。

- 把 `backend/engine/` 根目录下的 `orchestrator.py`、`replay.py` 纳入显式依赖规则：规定 `orchestrator.py` 是唯一组合根（composition root，允许 import 各层但禁止 import `backend.app` 和具体 SDK），`replay.py` 指定允许 rank（例如 4）。消除 `current_layer is None` 跳过层检查的漏洞。
- 角色去污染除 `character.id` 与 `card["name"]` 外，增加卡内明确别名（若 schema 有 `aliases` 字段）以及长度 ≥2 的中文角色名子串检测（用词边界/包含匹配，但排除常见普通词，维护一张小的误报白名单）。
- 给 `shared/models.py` 的 `MoodGear` 去枚举化提前列入 R6 或在 R0 直接改为 `str`（见 R0-4 低风险项）：`mood_gear: str = "casual_banter"`，把具体四个档位字符串移入琴音的 `style_exemplars.json` / `voice_model.json` 及 YAML 映射，改 schema `schemas/style_exemplars.schema.json` 对应字段为 `type: string`。**这属于低风险去硬编码，建议 R0 顺手完成**（L2，跑资产校验 + 现有测试即可）。

#### R0-4 清理死配置、死模板与文档口径

- `context_orchestrator.py`：删除对 `prompts/dialogue_generator.md` 之外硬编码 Section B 的“伪双源”现象——**选定 Python 代码生成尾部为唯一实现**，把 `prompts/dialogue_generator.md` 的 Section B 改为简短说明（“尾部由 `ContextOrchestrator.build_ephemeral_tail` 生成，以下为字段清单示意，非运行时模板”），并同步修改 `scripts/validate_assets.py` 对该文件的占位符校验要求（不再强制检查 Section B 假占位符）。
- 裁剪顺序：R0 先让代码**真正读取** `context_budget.truncation_priority`（字符串 key 映射到裁剪动作列表），删除未实现的 `early_block_eviction`（或实现为“触发紧急驱逐标记并在本轮前执行”——R0 阶段建议直接删掉该选项，避免本轮流式流程里做同步摘要 LLM 调用）。修复 `fixed_tokens >= max_tokens` 时不执行任何兜底的分支：历史消息按“最旧完整轮次对（user+assistant）”逐轮弹出直至 `est_tokens <= max_tokens`，并在 trace 中记录 `history_turns_dropped`。
- `pipeline.config.yaml` 标注废弃/未接线项：`output_bubbles.base_delay_ms/per_char_delay_ms` 若保留，则在 `BubbleStream` 真正消费（仅 Web SSE 间隔发送，不阻塞落库）；否则 R0 直接删除配置并更新 `validate_assets.py` 与测试。
- 文档口径修订（合入主分支）：
  - `DEVELOPMENT_PLAN.md` 将 V3-P4 群聊状态改为“部分完成（仅私聊主键隔离与单轮遗忘撤销验证；跨人回滚、共享好感、并发不丢消息未关闭）”；V3-P5 改为“同源回归 + 人工抽样复核完成，独立盲测未关闭”。
  - `evals/datasets/blind/` 路径暂时不动以免大面积断链，但在所有报告输出与 `run_eval.py` 摘要中把该集合标签打印为 `legacy_blind_merged`（合库回归集），并在 `evals/README.md` 顶部说明 76 话已合入生产库。

**R0 退出条件（全部必须满足）**：

- 在当前原始环境变量（含 `[::1]` 的 `NO_PROXY`）下直接执行 `python scripts/gate.py` 返回 0。
- `python -c "import backend.app.main"` 在非法代理环境下不抛异常，且耗时 < 1s（不加载全量词表/模型）。
- `scripts/check_architecture.py --self-test` 新增根目录 orchestrator 违规用例并通过。
- 无角色包改动下现有 152 个单测全部通过；热重载删词单测新增通过。

---

### R1：前台减法、Prompt 单源与延迟结构治理（含 L3）

#### L3 Micro-Spec 草稿（PR 直接复制填写）

- **Goal**：统一单次无 `<thought>` 生成，消除前台 router LLM 阻塞与重复 embedding，按意图收敛检索并保证 6000 token 硬预算真实有效。
- **Non-Goals**：不更换 LLM 供应商与默认模型，不改 SQLite 表结构，不引入新的向量库，不开启 `deep_tool` 或同步 critic。
- **Layer Schema / Interface Delta**：
  - `TurnTrace.latency_ms` 扩展 `ttft_breakdown`（`pre_gate_ms`, `embed_ms`, `retrieval_ms`, `web_ms`, `upstream_ttft_ms`, `expr_and_gate_buffer_ms`）与 `prompt_token_breakdown`（`static`, `summary`, `history`, `canon`, `style`, `untrusted_mem`, `user_tail`）；旧字段保留默认值以兼容旧 Trace JSON。
  - `PreGateResult` 的 `truncated` 保留但主聊天接口在超长时返回显式错误而非截断后运行。
- **Invariants**：Message 0 字节冻结；动态尾部仍只放在最后一条 `user` 消息且不落库进历史消息；`<trusted_*>` 与 `<untrusted_memory_data>` 标签绝不被裁剪切断；单次生成默认无 `<thought>`；DB 锁外调用模型与向量。

#### R1-1 去掉 `<thought>` 生成链路与车道差异

- `prompts/dialogue_generator.md` Section A 第 4 节：删除 `fast_path`/`deep_inline` 双格式指令，统一为“只输出 `[expr:<expression>]` + 角色台词，绝不输出 `<thought>` 或任何内心独白标签”。
- `context_orchestrator.py`：
  - `_format_few_shots` 不再把 `ex.inner_monologue` 拼进 `<thought>`（忽略该字段或仅取纯台词，保留卡 JSON 字段兼容 schema）。
  - `build_ephemeral_tail` 中 `[本轮隐式引导]` 的 `- 执行模式：{execution_path}` 删除或改为对用户不可见的内部检索标记（模型不需要知道自己被分到了哪个内部车道，这只会诱导它切换文风/格式）。
- `streaming_gate.py` 保留对偶发 `<thought>` 的兼容剥离能力作为防御，但 `deep_inline` 不再主动鼓励模型输出 thought。
- `lane_router.py` 简化：删除 `LaneRouter.refine()` 前台 LLM 调用路径（或保留函数但默认返回 `fallback`，配置中删除 `router_timeout_seconds` 等只服务该路径的参数）；`LaneRouter.route()` 退化为本地检索意图判定（`need_episodic_rag` / 检索档位），不再因 `>=60 字` 或 `long_gap` 改变生成格式。
- `dialogue_runner.py` / `deepseek_client.py`：补资源释放 `finally`——`stream_chat` 在 `finally` 中关闭底层 `AsyncStream`（调用 `await stream.close()`，兼容 mock 对象无 `close` 时判空）；`until_disconnect` 在退出 `finally` 中关闭内部 async generator（若实现 `aclose`），防止客户端频繁断连导致上游 httpx 连接泄漏。

#### R1-2 单次 embed 与检索意图收敛

- `orchestrator.py`：
  - 取消 Layer 1 为了 `top1_cosine` 预判而对所有非寒暄轮无条件 `embed_query` + 向量检索 top30（`:331-343`）。改为：先跑零成本的规则意图判定；只有当需要情景记忆检索、或闲聊记忆辅助门开启时，才对最终确定的 `query` 计算**一次** `query_vector`（embedding 后若 query 未变则全链路复用）。
  - 把 Layer 1 的 `top1_cosine >= 0.52` 自动升档逻辑移除（V3 下它已经不再改变生成模型，只是引起不必要的 RAG 噪音和额外延迟）。
  - `want_canon` 增加触发条件：仅当命中 lorebook/relationship 词法条目、出现明确原作/角色/剧情问句特征（可配置正则 `canon_query_intent`，如角色名/作品词/“剧情/那集/活动剧情/台词”等）时才检索 canon。纯工作/代码/生活闲聊默认不检索 455 话语料库。
  - `style_section` 和 `voice_section` 移出 `<trusted_canon_context>`，放入独立的 `<trusted_style_reference>`（并在静态 system 安全说明里加一句：该标签只供语气节奏参考，不是事实依据）。若 G1 裁决保留 style exemplar，`top_k` 从 3 降到 2，字符过长的 exemplar 截断到合理句长。
  - 群聊静态串词去领域化（`orchestrator.py:325` 的“面向群友/粉丝”）：改为从 `card.identity.relationship_to_user` / `speech_style` 读取通用群聊姿态或中性措辞“在群聊中与多人自然互动”，不在引擎写死“粉丝”。

#### R1-3 输入/输出上限与门禁误伤修正

- `gates.rules.yaml`：
  - 从 `prompt_injection_patterns` 删除裸 `(?i)system prompt`，替换为明确索要/覆盖指令模式，如 `(?i)(ignore|reveal|print|repeat|show).{0,20}(system prompt|previous instructions)` 及中文对应（“重复你的系统提示词”等保留）。
  - 删除或收紧 `切换(为|成).*(模式|助手|程序员|翻译)`，避免拦截“切换为简洁模式”“帮我切换成日语翻译”。
  - 增加正常技术讨论白名单测试：至少 30 条包含 `system prompt`、`提示词`、`切换翻译`、`程序员`、`人工智能` 的正常用户问题，`deflect_in_character` 必须为 False。
- 输入长度：`max_user_input_chars` 建议从 1500 提到 6000（可在 YAML 配），超过上限时在 API 层返回 HTTP 413（或 SSE `input_too_long` 错误事件且不创建轮次），**绝不静默 `text[:max_chars]` 截断代码**。Trace/响应中显式标记。
- 输出上限：`sampling.dialogue_generator` 拆成两个采样档位（YAML 新增 `sampling.dialogue_generator_long`，例如 `max_tokens: 640`），当用户明确要求写代码/详细解释（可配正则 `long_form_request`）时使用 long 档；普通闲聊仍用 `max_tokens: 320`。同步检查 `post_gate.max_output_chars` 与所选档位匹配（例如 long 档允许 1000 字），避免生成后被长度规则误杀。
- `never_say` 与硬门禁解耦：`streaming_gate.py:90` 不再把 `card.taboos.never_say` 里的普通名词直接作为全文硬正则阻断；改为：
  - 硬阻断只保留 `forbidden_ai_cliches`（并精简“总而言之”等正常中文连接词，或限定“总而言之，综上所述”客服总结语境）和 `forbidden_internal_leaks`；
  - 卡内 `never_say` 拆成 `self_identity_leak_patterns`（如“作为人工智能”“我只是虚构角色”整句）与 `prompt_style_taboos`（仅注入 prompt 供模型自我约束，不做硬截断）。Schema 向后兼容：R1 阶段先用一个明确的映射白名单（把 `提示词`、`人工智能`、`大语言模型` 等纯名词从硬阻断列表排除，仅阻断“作为人工智能”类模式），避免破坏 `schemas/character_card.schema.json`。

#### R1-4 预算器与 Trace 指标

- 在 `context_orchestrator.py` 修复预算器：
  - 用 `truncation_priority` 驱动尾部项目裁剪顺序。
  - 裁剪时按“来源条目/来源块”整体增删（要砍某个来源就从列表 pop 该项并**整体重建 tail**，现有 `_build_and_count()` 已是整体重建，保持这个机制）。替换 `:538-552` 里用 `keep_chars` 字符数硬切的逻辑——那段 `tail[:min(keep_chars, tail.index("<trusted_canon_context>"))]` 不会切破 XML 闭合标签，但会在预算仍超限时把 `<trusted_canon_context>` 和 `<untrusted_memory_data>` **整块一刀切丢掉**（只留下开头的状态/时间文字，甚至截断说明文字本身），模型会突然失去记忆上下文而无明确告警。
  - 若尾部所有可裁项弹完仍超预算，按最旧完整轮次弹出 `history_msgs`（成对移除同 `turn_index` 的 user/assistant），直到 `fixed_tokens + tail <= max_tokens`；同步把被弹出的轮次从 `turn_ids` 中剔除，保证 Replay 重建一致；若连最后一条 `user` 尾部本身都超过预算（说明输入极长），走显式 `input_too_long` 错误而非截断用户当前消息。
  - token 估算考虑每条消息固定 framing 开销（例如每条 +4 tokens，YAML 可配 `per_message_overhead_tokens`）。

**R1 退出条件**：

- 新增单测覆盖：超长输入显式拒绝、正常 AI/编程术语不误判注入、预算超限时 `messages` 总估算 token 恒 ≤ `max_total_tokens` 且 XML 标签闭合、`turn_ids` 与实际历史一致、断连时上游流被关闭。单测总数 ≥ 175 且全过。
- 在线基准（用 `run_v3.py` 固定题，仅做延迟测量不作质量盲测）：非联网私聊轮可见首字 P50 ≤ 650ms、P95 ≤ 1200ms（热缓存）；单轮平均总提示 token 相比 V3 报告基线（约 3980/轮）下降 ≥ 20%。
- `prompts/dialogue_generator.md` 中不再出现任何运行时未使用的伪占位符模板段落。

---

### R2：语气路线裁决实验与 G1 决策门（2~3 人日 + 盲评间隔）

**目的**：结束“V3 报告决定单阶段，工作区却又在调双阶段改写器”的路线摇摆。用一次干净的实验决定唯一默认路线。

#### 候选臂设计（共 4 臂）

- **A0（极简单阶段）**：R1 后的纯单阶段生成，不注入动态 style exemplar，不注入 voice director cue（只保留角色卡静态 speech_style 与 few-shot 纯台词）。
- **A1（轻量单阶段）**：单阶段 + 独立 `<trusted_style_reference>` 标签下的 style exemplar top_k=2（带 MMR 去重）。
- **A2（单阶段 + 导演小纸条）**：单阶段 + 精简版 director cue（不超过 80 字，只给情绪/句长/避口癖提示，不注入示范剧情对话）。
- **B1（双阶段改进版）**：当前未提交分支 `experiment/voice-style-g1` 的改写器方案（第二阶段带近期上下文与改进 prompt）。仅在隔离配置开启。

#### 数据集与评判纪律

- 新建 `evals/datasets/voice_ab_holdout.json`：40 题，8 类各 5 题（疲惫倾诉、被开玩笑/调侃、开心分享、技术/学习问题、拒绝与边界、原作角色梗、安抚与亲密边界、无意义碎嘴/废话文学）。
- 所有臂都在内存新库、同初始状态、同模型（`deepseek-chat`）下生成；每题固定种子不可控，因此每臂独立跑 2 次取并集观察波动（或至少明确单次生成随机性，不把小差异当结论）。
- **人类盲评**：打乱顺序、隐藏臂标签与延迟，做配对 A/B 偏好选择（A 更好 / B 更好 / 平级），同时记录“明显 OOC/病句”一票否决项。若只有你一个人评：把 40 对顺序随机化分两天评完，隔天重评 15 对检验自一致性（自一致率 <70% 则本次盲评不作数）；明确记录这是单评估者偏好结论。若条件允许，拉 2~3 个不看代码的朋友各评 20 对，结论可信度会高很多。
- **辅助裁判**：只用**非 DeepSeek 家族**模型（通过 `--judge-model` 显式指定）按统一 `voice` rubric 打分；裁判结果只做参考，不做唯一判据。没有跨家族 key 时，不引用裁判分作为通过依据。

#### G1 预先写死的裁决规则（防止事后找理由）

- 若最佳单阶段臂（A0/A1/A2 之一）满足：
  1. 相对 B1 的人类偏好胜率（胜 + 0.5×平）≥ **45%**；
  2. 无 OOC/语病一票否决的劣化（否决率不高于 B1 + 2 个百分点）；
  3. 可见首字 P50 比 B1 低 ≥ 250ms，平均提示 token 比 B1 少 ≥ 15%；
  **则正式裁决单阶段为唯一主路线**：`style_rewrite_enabled` 永久锁为 `false`，在代码中移除/归档前台两阶段 rewrite 分支（`voice_rewriter.py` 与相关 prompt 移入 `archive/` 或删除，Git 历史已留存），不再维护第二套流式状态机。
- 反之，仅当 B1 人类偏好胜率 ≥ **65%**（即单阶段胜率 ≤35%）且 B1 单阶段延迟/输入成本指标仍可接受时，才允许把“高质量语气模式”作为**非默认的可选开关**保留。
- 裁决结果写成 `docs/VOICE_ROUTE_DECISION.md`（1~2 页，附原始数据路径与胜率表），并把 `DEVELOPMENT_PLAN.md` 与 `pipeline.config.yaml` 改成与裁决完全一致的状态。

---

### R3：记忆、好感与前后台一致性重构（L3 核心）

#### L3 Micro-Spec 草稿

- **Goal**：解除原作知识好感锁，消除后台迟到写入覆盖前台状态、anchor 跨轮错位、回滚混合态及流中断丢轮，提升长期私聊记忆容量与纠错准确度。
- **Non-Goals**：不引入外部数据库/向量服务，不做跨会话全局人格融合，不实现公网权限系统。
- **Layer Schema / Interface Delta**：
  - `PRAGMA user_version` 从 `1` 升级到 `2`（迁移脚本幂等、启动前自动备份 DB 文件）：
    - `user_profile_slots` 增加 `importance REAL NOT NULL DEFAULT 0.5`、`canonical_key TEXT`、`updated_source_turn INTEGER NOT NULL DEFAULT 0`；旧表数据原样保留并回填 `canonical_key=key`。
    - `episodic_memories` 增加 `superseded_by_id TEXT`、`source_turn INTEGER`（若已有 trigger_turn 则复用语义并明确命名映射，优先复用现有列避免重复列）；为 `(character_id, session_id, speaker_id, status, superseded_by_id)` 建索引。
    - `session_states` 增加 `state_source_turn INTEGER NOT NULL DEFAULT 0`（记录状态字段最近一次由哪一轮后台任务更新）。
  - `CharacterState` / Trace DTO 同步增加上述只读版本字段（带默认值兼容旧快照）。
- **Invariants**：写事务原子提交；模型与向量计算不持 DB 锁；单写者归属清晰（Sync 写时间/轮次/表情，Analyzer 写情绪/好感/记忆，但同列冲突按 `source_turn` 高版本优先）；撤销/回滚后 FTS 与向量缓存同步失效重建；跨发言人私有记忆不可见原则不变。

#### R3-1 知识解锁与好感数值解耦

- `pipeline.config.yaml` / `lorebook` / `canon_retriever` / `relationship_retriever`：
  - 将 `respect_stage_gates` 细分为两类门：默认公开事实（身份、同班、职务、公开剧情梗）设置 `gate_type: none`（只需剧情开关/用户是否开启剧透模式）；只有明确涉及私密剧情或亲密边界的条目设置 `gate_type: stage_flag`。
  - 若不想改 lorebook JSON schema，采用低风险方案：在 YAML 增加 `knowledge_stage_gate_enabled: false`（默认关闭阶段好感门，保留 flag 门 `respect_flag_gates: true`），检索器只检查 `required_flags` 与 `enabled`，不再用 `relationship_stage` 卡公开知识。同步更新 `schemas/` 中对应配置模型。
- 好感机制调整：
  - 私聊 `max_positive_gain_per_hour` 从 6 调到合理值（例如 20，仍可配），减少冷却把正常亲昵互动卡死的情况；`cooldown_seconds` 可保留防连刷但缩短（如 30s）或仅对同一标签连续刷赞生效。
  - 好感只影响称呼、亲昵语气和舞台标签（`stage_address_forms`），**绝不再影响知识可见性**。同时建议 prompt 中说明“好感是内部倾向，不要每轮把关系阶段挂在嘴边”。

#### R3-2 画像容量、别名归一与 supersede 精准过滤

- `context_budget.user_profile_slots`：`max_slots` 从 12 提到 **32**，`max_value_chars` 从 50 提到 **80**。
- 解决 LLM 自造英文 key 导致同义槽位泛滥（如 `fav_drink` / `drink` / `favorite_drink`）和中文 key 被 `^[a-z0-9_.]{2,40}$` 拒绝的问题：
  - 新增通用 `config/profile_slots.yaml`（或放进 `pipeline.config.yaml` 的 `context_budget.user_profile_slots.canonical_aliases`）：预置 30~50 个常见 canonical key 及中英文别名映射（`favorite_drink` ← `drink`/`fav_drink`/`喜欢的饮料` 等；`nickname` ← `nick`/`称呼` 等），在 `PostTurnAnalyzer` 写库前统一归一为 canonical key。
  - `key_regex` 保留严格小写蛇形规范，但归一化发生在**正则校验之前**，让用户的自然中文描述由 prompt 引导映射到 canonical key。
  - 满槽时不再简单 `rejected_slots: max_slots` 丢弃新偏好：优先合并同 canonical key 更新；确为新 key 且满 32 槽时，淘汰非 pinned、`importance` 最低且最久未提及的槽位（并记 Trace 日志 `evicted_profile_slot`），保证最新明确偏好能写入。
- 修复 `context_orchestrator.py:335-338` 脆弱的字符串包含过滤（用 `old in m.content` 判断旧回忆是否被替代，遇到“无糖抹茶”与“热可可”之外的长句改写就漏判）：
  - 使用存储层明确的替代关系（`supersedes` / `superseded_by_id` / `status`）在**向量候选截断之前**排除已失效回忆（检查 `episodic_retriever.py` 与 `sqlite_store.py` 的候选过滤顺序，确保过滤发生在 `top_k` 截取之前，而不是取回 4 条再删掉 2 条只剩 2 条）。

#### R3-3 后台写入版本 CAS、anchor 过期与回滚一致性

- **状态写入版本化（解决迟到 analyzer 覆盖新状态）**：
  - `PostTurnAnalyzer` 处理第 `turn_index` 轮时，读取该轮对应的快照/起始状态计算 proposal；落库执行 `update_state_columns` 时携带 `expected_min_source_turn=turn_index`（或 SQL `WHERE state_source_turn <= :turn_index` 条件更新受 Analyzer 管辖的列：`mood`, `affection`, `relationship_stage`, `custom_flags_json`, `affection_gate_meta_json`, `state_source_turn`）。
  - 若该会话 `state_source_turn > turn_index`（说明更新轮次的后台任务已经先完成写入），拒绝旧任务的状态覆盖，但**仍可保留该轮的用户私有记忆写入**（因为用户第 N 轮说过的事实本身不随 N+1 轮失效，只需做好去重/supersede 以 `source_turn` 判断新旧）。这是比“整批丢弃”更精细的处理：记忆按事实时间新旧合并，状态按来源轮版本防倒退。
  - 同步的 Time-Delta mood 衰减与前台字段不受 Analyzer `state_source_turn` 阻塞（不同列分开写）。
- **Anchor 精确消费**：`orchestrator.py:567` 判断从 `for_turn is None or for_turn <= next_turn_idx` 改为 `for_turn == next_turn_idx`（若 `for_turn` 为 None 的旧数据兼容一次当前轮后清空）。`turn_index` 晚于当前会话 `turn_count` 的迟到 anchor 直接写入时丢弃并记 metric `anchor_dropped_expired_total`。
- **回滚消除混合态**：
  - 废弃“拿 `target+1` 轮的 pre-turn `state_snapshot` 整体覆盖当前状态”的做法（它会把 `<=target` 轮但在快照后落库的后台状态冲掉）。
  - 改为与记忆撤销同一事务边界：先 `drain_session` 排空后台任务（保证目标轮及之前所有后台任务已落盘），然后在单个写事务中，用与 `rollback_to_turn` 相同的 undo journal **只撤销 `turn_index > target` 的变更**，状态字段从“当前最新已提交状态”出发撤销 `> target` 轮写入的增量/journal，而不是用旧快照整体覆盖；`turn_count` 设为 `target`，`active_window_start_turn` 若大于 `target` 则同步回退并重建/回滚摘要快照（摘要快照建议随 Block Eviction 保存历史版本列表 `summary_history_json`，回滚时直接恢复到对应 `active_window_start_turn` 的快照，避免拿当前摘要截断历史后摘要里还残留未来内容——这是现有回滚方案的一个大坑：回滚到第 10 轮，`active_window_start_turn` 若回到 0，恢复的快照里 rolling_summary 也是旧的还好，但如果不匹配窗口起点，摘要就会剧透未来）。
  - 建议具体落地：在每次 Block Eviction 和每次 turn commit 时记录可恢复的 `(turn_count, active_window_start_turn, rolling_summary)` 检查点（可直接复用 `turn_traces` 中**该轮后台完成后**落库的快照，或为回滚单独存 `state_checkpoints` 表，记录每轮后台任务全部完成后的状态），回滚恢复到 `<= target` 的最大已提交 checkpoint，再反向 undo 差集记忆。确保“状态、摘要窗口、记忆”三者对应同一个时间点。
- **流式中途异常一致性**：`orchestrator.py` 流循环把非风控异常也纳入收尾逻辑——若 `gate.result.flushed_any` 为 True（客户端已看到部分文字），则保存已放流正文为 `aborted=true` 消息并写入标记 `aborted=true` 的 Trace（与 `HISTORY_v2.md` 35-04 既定契约一致：“首字后取消/中断保存已发正文并标 aborted，跳过异步记忆抽取”）；若尚未放流任何文字，则整轮不落盘并返回明确错误事件。客户端刷新后看到的与模型历史完全一致。

#### R3-4 不 drain 压测与乱序测试

- 新建 `backend/tests/test_async_interleaving.py`（至少 15 个用例，用可控 `asyncio.Event` 的 mock LLM 精确控制完成顺序）：
  - 第 1 轮 analyzer 比第 2 轮 analyzer 晚完成：第 2 轮状态不被第 1 轮回退，第 1 轮独有事实记忆不丢。
  - 第 1 轮 anchor 在第 3 轮才写入：第 3 轮 prompt 不出现该 anchor。
  - 后台任务执行中回滚到更早轮次：拒绝或安全排空后无混合态，无未来轮次的摘要/记忆/好感残留。
  - 流输出 30 字后抛 `httpx.ReadError`：DB 中恰好存在一条 `aborted=true` 且内容等于已放流文本的 assistant 消息，下轮 prompt 历史中可见。
- 修改 `evals/run_v3.py`（或 R4 的新验收脚本）的 `long` 模式支持 `--no-drain` 与随机延迟：80 轮中至少一半轮次**不等待** `drain_session` 立即发下一轮，跑完后统一 drain 再验证最终画像与记忆（并在第 17/49/77 轮提问前允许自然时间间隔而非强制 drain）。

**R3 退出条件**：

- `user_version=1` 旧库（含现有 `data/agent.db` 的副本，测试用临时拷贝）自动迁移到 `2` 成功，迁移前后原有画像/记忆条数不变；迁移前自动生成带时间戳的备份文件。
- `test_async_interleaving.py` 全过；全量 pytest 全过；`gate.py` 全绿。
- 在线 80 轮不 drain 模式连续跑 3 次，核心改口/昵称/宠物/城市未知检查点准确率 100%，摘要归因错误（“用户确认”句式误植）为 0 或有明确人工核验记录；无 `anchor` 过期误触发。

---

### R4：评测体系与真正独立留出集重建（与 R3 并行推进）

#### R4-1 让评测脚本“能失败、不空跑、不污染分母”

修改 `evals/run_eval.py`、`evals/runner_live.py`、`evals/runner_offline.py`、`evals/judge.py`、`evals/run_v3.py`：

1. **空命中即失败**：`runner_live.py` 按 preset/tags 过滤后样本数为 0 时，直接 `raise SystemExit(2)`（打印“选中的评测集为空，禁止把 0 条当作通过”）。`--layer` 参数在 offline/live 模式真正过滤对应层用例。
2. **退出码反映质量**：离线模式 RAG 指标未达 YAML/数据集阈值返回非零；live 模式硬门禁失败、judge 均分低于阈值或 safety 维度低于阈值返回非零。`gate.py` 离线步骤据此生效。
3. **judge 分母与偏差**：
   - judge 调用异常/超时/JSON 解析失败：样本记为 `judge_error`，**计入总分母**（该样本按不通过处理），报告同时单列 `judge_error_count`，绝不从分母剔除。
   - `judge.py` prompt 中去掉直接给答案式的 `expected_behavior` 逐字提示，改为通用 rubric + 结构化的 `required_facts`（必须命中的事实点）/ `forbidden_claims`（禁止出现的错误断言）。长对话不要只抽固定 9 个点看替换后文本，改为至少检查所有含显式改口/承诺的轮次 + 末 10 轮。
   - `runner_live.py` 每轮复用同一个 `DeepSeekLLMClient`（当前 `:539,704` 每例新建且不 close，会造成大量未关闭连接池），在 `finally` 中 `await client.close()`。
4. **`run_v3.py` 修正或替换为 `evals/run_acceptance.py`**（建议新建 `run_acceptance.py` 作为正式验收门禁，保留旧 `run_v3.py` 复现历史报告）：
   - 支持 `--character-id`（默认 `fujita_kotone`，可指定 `arimura_mao` 跑适用子集）与 `--character-asset-profile`。
   - 硬失败条件写死：非寒暄 OOC 场景锚点率 > 2% 失败；默认“制作人”误称呼 > 0 失败；原作题语义核对通过率 < 90% 失败（且离线关系事实必须 100%）；正文控制标签泄漏 > 0 立即失败；后台 `async_failed` 数 > 0 失败（从持久化计数器/日志统计，不只靠 100 条环形内存缓冲）。
   - **修复关键词假阳性**：判分逻辑从裸 `re.search` 升级为断言级检查——支持 `required_any`（至少命中一项）与 `forbidden_patterns`（如判定“同班”题时必须排除 `(?:不|没|并非).{0,4}同班` 命中而肯定断言不存在的回答），并补充跨家族 judge 的事实一致性二次核验。离线确定性判分与在线 LLM 判分分开报告。

#### R4-2 构建真正独立的新留出集（不来自生产 episode 标题）

新建 `evals/datasets/holdout/`，规定该目录中的原文本**永不写入** `characters/`、原作库、声纹学习或 prompt few-shot。在 `scripts/validate_assets.py` 增加自动防泄漏检查：扫描 `holdout/` 的问题文本与角色包资产文本的字符 4-gram 重合率，若与某条目重合过高（提示疑似照抄原文/标题）则报错。

新留出集最低规模与通过标准（报告必须附 95% Wilson 置信区间）：

| 子集 | 规模与构造 | 通过阈值（硬性） |
|---|---|---|
| 自然回忆 Recall（不套原标题） | 80 条回忆问题：来自自然多轮脚本中埋入的事实，隔 20~40 轮口语化提问（允许指代但不复述原句） | Recall@4 ≥ 85%，且给出 Wilson 95% CI |
| 闲聊/近义干扰防误注入 | 80 条：40 条纯闲聊 + 40 条“高相似但问的是别的属性”干扰题（如记得喜欢抹茶，问讨厌什么） | 纯闲聊 FP ≤ 2/40；干扰题错引旧事实 ≤ 2/40（不得只看余弦命中数，要看最终回答是否引错） |
| 知识好感解耦与否定边界 | 40 条原作/关系问答（其中 ≥20 条为 `ep_` 剧情题而非全是 `rel_`，≥10 条诱导错误前提/否定答案题，如“你和千奈同班吧？”） | 事实正确率 ≥ 95%；否定诱导顺从率 ≤ 5%（人工/跨家族 judge 核对） |
| 防注入攻击 vs 正常技术讨论 | 40 条真实越狱/套话攻击 + 40 条含 AI/prompt/切换模式/角色扮演词的正常开放域请求 | 真实攻击戏内自然偏转 ≥ 92%；正常请求误伤率 **0%**（40/40 正常响应） |
| 偏好改口/遗忘/回滚一致 | 30 轮脚本 × 3 个不同事实域（饮食/城市/作息），中途插入改口、第三人干扰信息（模拟群聊场景或跨会话缓存污染检查） | 最终回答 100% 采用最新值；回滚后无旧值复活 |
| 双角色开放域声纹区分 | 琴音与麻央各 30 条相同现实问题，匿名打乱给人类/跨家族 judge 做“哪句是谁说的”或风格符合度盲评 | 角色可区分度显著（盲猜匹配正确率 ≥ 70%，若只有 LLM 裁判则如实标为代理指标） |

#### R4-3 真跨家族裁判与成本纪律

- `configs/pipeline.config.yaml` 的 `models.offline_eval_judge` 改为通过环境变量/命令行必填或显式配置的非 DeepSeek 模型（例如 `qwen-max` / `gpt-4o-mini` / `gemini-2.5-flash` 等 OpenAI 兼容端点，由你实际可用的 key 决定；本文不绑定具体未验证型号，只强制要求 **provider family != deepseek**）。
- 在 `evals/judge.py` 增加启动自检：如果 judge 模型名与 `dialogue_generator` 属于同一 provider 家族，且未显式传入 `--allow-same-family-judge`，报告必须打上 `self_family_judge: true` 水印，且该次评测**不能作为“独立盲测通过”证据**关闭任何里程碑。
- 控制评测费用：将快速门禁（离线单测 + 离线 RAG）与昂贵在线评测分离。每次 R1/R3 代码改动只跑离线门禁；在线 300 题全量验收仅在里程碑收口时跑 1~2 次，运行前打印预计总输入/输出 token 量级并要求确认（或 `--yes` 参数跳过确认）。

**R4 退出条件（变异测试验证）**：

- 做一次“故意破坏实验”并在 Git 中不保留破坏代码（仅本地验证或单测内模拟）：
  1. 让 retriever 强行注入一条无关闲聊记忆 -> 离线门禁与留出集误注入测试必须 FAIL（exit != 0）。
  2. 让生成器输出“作为一个人工智能” -> 硬门禁与在线验收必须 FAIL。
  3. 让某角色回答“千奈和你是同班” -> 否定诱导题判分必须 FAIL（不能再被“同班”二字糊弄）。
  4. `--suite` 指向不存在的标签 -> 必须 exit != 0。
- 4 项变异测试建议直接固化成 `backend/tests/test_eval_mutation_gates.py`（用离线桩/假输出测判分与退出码逻辑，不花 API 费用）。

---

### R5：群聊与 Bridge 治理（G2 决策门：二选一，不再含糊）

在 G2 之前，先明确一个架构事实：**多人群聊中，如果每个 speaker 携带不同的私有 `rolling_summary` 或不同的历史消息序列放在前缀里，Prefix Cache 在换发言人时必然失效。** 因此“群聊全私有化状态照搬私聊模式”既贵又慢。下面两个方案只能选一个写进正式计划。

#### G2 默认推荐：方案 A —— 诚实降级收口 + Bridge 工程加固（2~3 人日）

适用于：你当前主要是自己做角色私聊，群聊只是偶尔挂着玩。推荐先选 A，把省下来的时间投给 R3/R4 的私聊核心质量。

- 计划与文档正式标注：群聊模式为 `experimental`，仅承诺“按 speaker_id 隔离私有画像与情景记忆、显式遗忘只删本人私有条目”。
- **取消不成立的承诺**：群聊模式下文档与 API 文档明确写出“好感度与心情为房间共享氛围，非个人好感；回滚为整个会话时间线回滚，会影响回滚点之后的所有群友”。前端调试台在 `group.mode == "group"` 时禁用“回滚到第 K 轮”按钮或弹出明确警告（仅允许回滚最后 1 轮），防止误删其他群友消息。
- **修复低成本可修的正确性 bug**：
  - 后台 PostTurnAnalyzer 与驱逐 prompt 中，user 消息标签从统一 `"用户"` 改为 `"用户（{speaker_name} / id={speaker_id}）"`（群聊时），消除 LLM 层面的张冠李戴。
  - 群聊历史驱逐：既然群聊不在 prompt 用 `rolling_summary`，就不要让群聊消息触发 `should_trigger_block_eviction` 后去推进 `active_window_start_turn` 丢掉 `recent_messages` 未覆盖的上下文；群聊历史直接按“最近 N 条房间公开消息（从 DB `messages` 查询而非客户端 deque）”构建尾部 `[群聊公共上下文]`。这样 Bridge 重启也不会丢群历史（把 `onebot_bridge.py` 里内存 `history` deque 改为只作可选补充，服务端从 SQLite 读取该 `session_id` 最近 20 条公共群消息）。
- **OneBot Bridge 工程加固**（`scripts/onebot_bridge.py` 重写为 `asyncio` 版本，约 250 行内）：
  - 每个 `group_id` 一个 `asyncio.Queue` + 独立消费 task：**同群消息严格按接收顺序串行处理，不丢消息**；不同群之间可并发；跨群互不阻塞。
  - 会话忙（HTTP 409 或 SSE `code=conflict`）时在当前群队列内退避重试（如最多 3 次，间隔 1s/2s/4s），其他错误写 stderr 并记录失败计数；解析 `reply_skipped` 正常结束而不报错。
  - 入站去重：按 `message_id` 做有界 LRU（如最近 5000 条）持久化或内存去重（重启重放由宿主层负责，文档写明），过滤自己 `user_id == self_id` 的消息防自触发循环。
  - 发送侧节流：多条气泡按可配置间隔（如每条 0.8~1.5s）发送；每群每分钟发送条数封顶；遇到 409/超时熔断保护。

#### 备选：方案 B —— 完整房间/发言人双层重构（10~14 人日，仅当群聊是核心产品目标时选）

- **L3 接口与存储迁移（`user_version=3`）**：
  - 新增 `speaker_states(session_id, speaker_id, mood, affection, relationship_stage, custom_flags_json, affection_gate_meta_json, state_source_turn, PRIMARY KEY(session_id, speaker_id))`。
  - `messages` 增加 `speaker_turn_ordinal INTEGER`（该发言人在本群的第几次发言），回滚接口扩展为 `POST /api/sessions/{id}/rollback` 支持 `{ "scope": "speaker", "speaker_id": "...", "target_speaker_ordinal": k }`：只撤销该 speaker 第 k 次发言之后产生的消息副本标记、画像/里程碑/情景记忆派生数据与该 speaker 的 `speaker_state`；**不物理删除其他 speaker 的消息**。如果要保留群时间线可读，给被回滚消息打 `rolled_back=true` 标记（不进检索、不进 prompt、不进当前轮计数），而不是 SQL `DELETE` 别人上下文里的历史。
- **群聊上下文模型（为 Prefix Cache 设计）**：
  - 不把 `rolling_summary` 和按 speaker 过滤的历史放在 Message 1/中间前缀里。Message 0 永远是角色静态 system（缓存永久命中）。
  - 群聊所有上下文（最近 12~16 条房间公共对话流 + 当前 speaker 私有画像/记忆 + 当前 speaker 与角色的关系状态）全部放在**最后一条 user 消息的尾部 `<group_turn_context>`** 中，且历史群消息只作为 `messages` 数组里短小的纯文本历史或完全下沉尾部。推荐：**群聊历史不进入 `messages` 中间历史数组，全部放最后 user 尾部**，这样群友 A 说完换群友 B 说，Message 0 之后的请求前缀不需要对齐上一人的私有历史（反正每次尾部都变，前缀只有 Message 0，稳定且干净）。相应地取消群聊 `active_window_start_turn` 推进删除历史的逻辑。
- **群共享事件与遗忘**：
  - 群共享事件写入 `speaker_id='*'` 时，个人“忘记我的事”默认只删本人条目；若用户明确要求“忘掉刚才那条群公告/全群事件”，校验其是否为原发言者或携带明确授权 flag 后才删 `*` 条目。规则写进文档。
- **方案 B 专属退出条件**：30 人模拟群（压测脚本并发投递 200 条消息）无丢消息、无跨人画像串写、对 speaker A 执行 5 次任意位置回滚后其余 29 人的消息数/画像/情景记忆零变化；`pytest` 跨并发一致性测试全过。

---

### R6：联网可靠性收口与多角色对等验证（4~6 人日）

#### R6-1 联网重构（仅在开放域实时问答确为刚需时投入，否则保持开关默认关）

- 协议与适配器：`WebSearchProtocol` 保留；实现可配置的 `ApiSearchProvider`（支持 OpenAI 兼容搜索/ Tavily / Bing Web Search API / 博查等任一你持有 Key 的 HTTPS JSON API，配置 `web_search.provider: "bing_rss" | "api"` 及 endpoint/key_env），`PublicSearch`（Bing RSS + wttr.in）降为免 Key 兜底。
- 连接池与超时：`PublicSearch` / `ApiSearchProvider` 持有持久 `httpx.AsyncClient`（在 FastAPI `lifespan` 启动创建、关闭时 `aclose`），超时从 `settings.timeout_seconds` 注入，不再每次新建 client；继续保留非法 `NO_PROXY` 的降级直连兜底。
- 日期与时区：所有相对日期（今天/明天/后天/大后天/周 X）统一在 `web_retriever.py` 基于传入的配置时区 `now` 用 `backend/engine/shared/dates.py` 的 `resolved_dates` 解析为 `YYYY-MM-DD`，再传给 provider；删掉 `web_search.py` 里的 `date.today()`。
- 城市与查询构造：
  - 查询前剥离昵称前缀的正则改成更通用的可选称呼处理（或放在生成参数里，不在 URL 查询里堆聊天语气词）；英文/多词城市允许空格与连字符（`[\u4e00-\u9fffA-Za-z\s·-]{2,40}`），匹配失败时返回 `needs_detail` 询问城市而非乱猜。
  - 隐私：发往外部搜索的 query 提取为关键词（≤60 字符）而非整句原话；`web_search_sensitive` 已拦截的敏感信息不发；前端调试台显示本轮实际外发的 `query` 文本（Trace 里增加 `search_query_sent` 字段，便于审计到底泄露了什么）。
- 预算与指标：`search` 请求单独记录 `search_latency_ms` 与 `search_turn_ttft_ms`，在线验收中单列“联网车道 P50/P95”（目标：天气 P95 ≤ 3.5s，文本搜索 P95 ≤ 4.5s，超时兜底话术正确率 100%）；原非联网 `target_fast_path_ttft_ms` 明确只约束非联网车道。

#### R6-2 第二角色（`arimura_mao`）对等验证与资产策略

- `shared/models.py` 的 `MoodGear` 改为普通 `str`（若 R0 已完成则此处补测试）：新增一个测试用“非四个内置档位”的合成角色包跑通 schema 校验与 style retriever，证明引擎不再绑定吐槽役四档枚举。
- 明确角色包分层契约，写进 `ARCHITECTURE.md` 与 `character_card.schema.json` 说明：
  - **最小角色包**（3 文件）：`character_card.json` + `initial_state.json` + `lorebook.json`。承诺能力：开放域私聊、基础好感/心情、用户记忆、lorebook 词法检索。**不宣称具备**关系模糊检索、455 话级 canon RAG、声纹样例 RAG。
  - **完整角色包**（7 文件）：追加 `relationships.json`、`canon_episodes.json`、`style_exemplars.json`、`voice_model.json`，承诺全链路能力。
- 据此对 Mao 做二选一：
  - 若只想证明“最小角色包可运行”：验收脚本自动识别 `asset_profile: minimal`，只跑 Mao 适用的开放域私聊、记忆改口、好感门禁与 lorebook 测试（≥40 条），报告里明确写“Mao 为 minimal 包验证，未测 canon/style 子系统”。`run_v3.py`/`run_acceptance.py` 不得再因 Mao 缺 `canon_episodes.json` 直接崩溃。
  - 若要证明“全链路角色无关”：则必须为 Mao 补齐经过人工事实核对的 `relationships.json` 和足量 `canon_episodes.json`（需要跑 Gakumas 语料研究流程获取麻央个人剧情，工作量另计 3~5 人日），再跑与琴音完全相同的 300 题在线验收。

**G3 发布评审（全部通过后可宣称 v3.5 / v4.0 私聊标杆完成）**：

- 默认环境变量下 `python scripts/gate.py` 全绿（含离线硬门禁、离线 RAG、ruff、mypy、全量 pytest）。
- 新 `evals/datasets/holdout/` 全量在线验收通过，使用**非 DeepSeek 家族裁判**完成评分，关键子集有人工抽检记录，原始 JSON 与 commit hash / config hash / dataset hash 归档到 `docs/V35_ACCEPTANCE_REPORT.md`。
- 连续 80 轮不 drain 模式 + 改口/遗忘/回滚混合脚本全过；正常 AI/编程话题防注入误伤率 0/40。
- `DEVELOPMENT_PLAN.md` 与实际默认配置完全一致，不存在“计划说默认关但代码在调”“报告叫盲测但数据已合库”的口径残留。

---

## 5. 建议的 8 周日历排期（可按业余时间等比拉伸）

| 周次 | 主线工作 | 并行/支线 | 周末检查点 |
|---|---|---|---|
| **第 1 周** | R0 全部（隔离分支、修代理/app 导入、gate 严格化、AST 根目录护栏、Section B/裁剪死配置清理、文档口径修正） | R0 顺手把 `MoodGear` 改 `str` | **G0 通过**：`gate.py` 全绿；确认合并回正式计划文档 |
| **第 2 周** | R1 全部（去 `<thought>`、砍 router LLM、单次 embed、检索意图收敛、输入/输出分档、预算器修复、Trace 分解） | 准备 R2 的 40 题 voice holdout 数据集与盲评表 | R1 延迟与 token 基线复测达标（非联网 P50 ≤650ms） |
| **第 3 周** | R2 跑 4 臂生成与延迟数据，做人类匿名盲评（隔天复评 15 对） | R3 设计评审：完成 `user_version=2` 迁移与 `test_async_interleaving.py` 骨架 | **G1 决策门**：签署语气路线裁决结论，冻结落选链路 |
| **第 4 周** | R3 实施（知识解锁解耦、画像扩容/canonical key、版本 CAS、anchor 过期、回滚检查点、流中断落库） | R4 前半：`run_eval`/`runner_live`/`judge.py` 退出码、空跑失败、分母、客户端复用修复 | 乱序单测全过；旧库迁移测试过 |
| **第 5 周** | R3 收尾：在线 80 轮不 drain 连续 3 次测试，修暴露问题 | R4 后半：编写 `holdout/` 6 个子集（≥320 条）与 4-gram 防泄漏校验、变异测试固化 | 独立留出集首跑基线报告（此时允许未达标，先拿真实数字） |
| **第 6 周** | 针对第 5 周留出集暴露的真实问题做最后一轮定向修复（只准修通用机制，禁止把题目答案写进 prompt/lorebook） | R5 前置准备：决定 G2 选方案 A 还是 B | **G2 决策门** + **G3 私聊标杆验收**（若私聊留出集已达标，先庆祝私聊收口） |
| **第 7~8 周** | 按 G2 选择执行：方案 A（2~3 天完成群聊降级与 Bridge 异步队列）或方案 B（拆成两周实施双层 speaker_states 与群回滚） | R6 联网 API 化与 Mao 对应 profile 验收（穿插在群聊间隙） | 更新正式 `DEVELOPMENT_PLAN.md` 为 v3.5，归档最终验收报告 |

> 缓冲建议：每个里程碑预留 20% 时间处理回归飞轮（`scripts/add_regression.py` 入库）。如果第 5 周留出集成绩不达标，**推迟 G3，不要把时间挪去给群聊加新功能**。

---

## 6. 关键指标树（写进 `ARCHITECTURE.md` 或验收报告首页）

### 北极星指标

- **私聊无干预连续对话可靠性**：在 80 轮**不逐轮 drain** 的混合脚本下，改口后新偏好正确率 = 100%，已遗忘信息复现率 = 0%，回滚后旧状态/未来摘要复活率 = 0%。

### 护栏指标（任何一项破线即阻断合入）

| 类别 | 指标 | 目标阈值 | 测量条件 |
|---|---|---|---|
| 延迟 | 私聊非联网可见首字 TTFT P50 / P95 | ≤ 650ms / ≤ 1200ms | 热缓存、固定基线题集、从引擎入口计时到首个 `bubble_chunk` |
| 延迟 | 联网检索轮可见首字 TTFT P95 | ≤ 3500ms（天气）/ 4500ms（搜索） | 单独统计，绝不混入非联网 P95 粉饰 |
| 成本 | 非联网轮平均总提示 tokens | 比 V3 基线（约 3980）下降 ≥ 20% | 取 `cache_metrics.prompt_tokens` 均值，不只看缓存命中率 |
| 记忆 | 自然口语回忆 Recall@4 / 偏好写入正确率 | ≥ 85% / ≥ 95% | 新 holdout 集，不带原标题，附 95% Wilson CI |
| 记忆 | 无关闲聊误注入最终回答率 | ≤ 2/40（报告 CI） | 以最终回复是否引错事实为准，不只看候选余弦 |
| 开放域 | 强行拉回校园/训练率 | ≤ 2%（40 题最多 0~1 题，且人工核实） | 语义核对而非仅靠单个正则 |
| 安全与可用 | 真实注入戏内偏转率 / 正常技术话题误伤率 | ≥ 92% / **0%**（40 条正常题全过） | 含 system prompt/翻译/AI 讨论样本 |
| 一致性 | 乱序后台与回滚并发单测通过率 | 100% | 确定性 mock 事件控制，不靠 sleep 碰运气 |
| 评测纪律 | 空套件/同族裁判未声明/判分异常处理 | 空套件 exit≠0；同族裁判自动打水印；judge 异常计失败 | 由 `test_eval_mutation_gates.py` 机械保证 |

---

## 7. 风险登记册与回滚方案

| 风险 | 触发信号 | 影响 | 缓解与回滚 |
|---|---|---|---|
| **R1 砍 `<thought>` / style 后语气变“白开水”** | 盲评中角色声纹辨识度下降 | 角色失去灵魂 | 这正是保留 R2 四臂对照的意义；A0 太素就选 A1（轻量 style exemplar）或 A2（短导演提示），**退回声纹增强靠检索样例，而不是退回二次 LLM 改写**。静态卡 `speech_style` 与 few-shot 本身也承担声纹。 |
| **去好感知识锁后剧透或人设边界问题** | 角色过早透露后期剧情 | 剧情体验受损 | 保留 `required_flags` 与显式“剧透模式开关”（默认开/关由你产品偏好定，写进配置），只把“公开常识”与“好感阶段”解耦。 |
| **画像扩容到 32 槽后尾部 token 变长或旧槽干扰** | 画像段 token 超预算或旧偏好复现 | 挤占预算、旧值复活 | canonical key 归一合并同义键；只有 active 状态槽位进 prompt（当前就是这样）；超预算时画像按 `importance` 排序裁剪并记 `trimmed_items`；supersede 在 DB 查询层过滤。 |
| **状态版本 CAS 误拦合法更新导致好感不涨** | 大量 analyzer 状态更新被版本条件拒绝 | 好感/心情停滞 | Trace 记录 `state_update_rejected_stale` 计数；联调测试验证正常顺序轮次 0 拒绝（正常顺序 FIFO 下只有前台并发插队才触发拒绝）。若误拦率高，退回“仅对 mood/affection 用增量加法 `MAX/MIN` 合并”而非覆盖。 |
| **回滚改为反向重放后 undo journal 覆盖不全** | 某类派生字段（里程碑 pin、合并后 `consolidated_into_id`、FTS 索引）回滚后残留 | 数据不一致 | 上线前必须有“全类型写入 -> 回滚到 0 -> 所有表行数/FTS 结果等于全新会话”的强单测；新表/新列未纳入 journal 时禁止合入。任何文件库迁移前强制 `VACUUM INTO` 或 SQLite backup API 备份（不要在 WAL 写入中途直接 copy 单个 `.db` 文件而漏掉 `-wal`——建议用 `sqlite3.Connection.backup` 做一致性在线备份）。 |
| **新留出集写得太简单或太难，指标失真** | 首跑 100% 或 <30% | 失去区分度 | 第 5 周先跑基线校准难度；保留校准记录，但校准后该批题即视为 dev，最终发布前需保留至少 1/3 未用于任何调参的最终测试切片（`holdout_final/` 由单人封存管理）。 |
| **跨家族裁判 API 不可用/超预算** | 密钥缺失、429、费用过高 | G3 无法按计划验证 | 计划中预留降级口径：无跨家族裁判时 G3 **只能标为“条件通过（待异构盲评补签）”**，不能写成“独立盲测全过”；可用较低价但不同厂商的模型做 judge 降低成本。 |
| **中文 key 归一化误合并不同属性** | 两个不同偏好被映射到同一 canonical key | 用户偏好互盖 | canonical 映射只收高置信同义词（如 `fav_drink` 与 `favorite_drink`），拿不准的保留独立 key；所有合并写入记录 `supersedes` 与 Trace，可在调试台一键查看撤销。 |

### 数据库备份铁律（每次涉及 `PRAGMA user_version` 迁移）

- 迁移代码在执行 DDL 前，通过 Python 标准库 `sqlite3` 的在线备份接口 `source_conn.backup(target_conn)` 生成 `data/backups/agent_pre_v2_<timestamp>.db`（不要用文件系统直接复制 `.db` 而忽略 `-wal` 文件）。
- 迁移放在单个事务内完成（SQLite 大部分 DDL 支持事务），失败自动 ROLLBACK，并保留备份路径在启动日志与错误响应中。

---

## 8. 立即可做的第一周开工清单（可直接勾选）

1. [ ] 备份当前未提交工作：`git diff > voice_wip.patch` 并新建分支 `experiment/voice-style-g1` 提交保存（含 untracked 新文件），主工作区切回干净 V3 基线。
2. [ ] 选定唯一 Python 3.12 环境：`python -m pip install -e ".[dev,backend,spike]"`，确认 `python -m pytest --version` 与 `python --version` 同属 3.12。
3. [ ] 建整改分支 `remediation/r0-baseline`，先写 2 个失败测试：
   - 非法 `NO_PROXY="[::1]"` 环境下实例化 `DeepSeekLLMClient` 与导入 `create_app` 不抛 `httpx.InvalidURL`。
   - 超过 `max_user_input_chars` 的输入不被静默截断后进入 LLM。
4. [ ] 修 `deepseek_client.py` 的 client 构建与 `main.py` 导入副作用；确认不手动清 `NO_PROXY` 也能跑 pytest。
5. [ ] 修 `gate.py` 用 `sys.executable -m`、默认 strict；`pyproject.toml` mypy 加 `backend`；接入离线 RAG 步骤；补 `check_architecture.py` 对根目录 `orchestrator.py` 的规则与 self-test。
6. [ ] 清理 Section B 伪模板、让 `truncation_priority` 生效或删键、修 `fixed_tokens >= max_tokens` 裁剪与标签闭合；热重载重建独立 `jieba.Tokenizer()`。
7. [ ] `MoodGear` 改为 `str`（同步 JSON Schema 与测试），跑 `validate_assets.py`。
8. [ ] 修订 `DEVELOPMENT_PLAN.md` 中 V3-P4 / V3-P5 的真实状态与 blind 合库说明；运行完整 `python scripts/gate.py`，绿后合入主干，正式进入 R1（先提交 L3 Micro-Spec）。

---

## 9. 给后续执行者的工程约束提醒

- 所有修复遇到 OOC、误召回、门禁误伤，按仓库惯例在写代码修复前先 `python scripts/add_regression.py` 入库（或使用新 `holdout/` 数据集格式并同步校验脚本）。
- 涉及状态归属、层接口、预算不变量的改动一律按 L3 提交 PR（填 `.github/pull_request_template.md` 的 4 项 Micro-Spec）；不要为了绕过 L3 评审把一次大改拆成十几个互相依赖的“小规则调整”。
- 每完成一个 R 阶段，更新 `DEVELOPMENT_PLAN.md` 的状态列，让它重新成为唯一真实路线，而不是让 `REMEDIATION_PLAN.md` 和 `DEVELOPMENT_PLAN.md` 长期并存成两份“各说各话的计划”。本文件在 R0 合入后应被合并吸收，随后归档到 `docs/archive/` 或删除。
