# 《学园偶像大师》角色语料搜索与原作建模方法论（Playbook）

> **适用范围**：本方法论**严格仅面向《学园偶像大师（学園アイドルマスター / Gakumas）》**登场角色。不适用于其他 IP 作品。
> **标杆实证**：已完整跑通首个标杆角色「藤田ことね（`fujita_kotone` / `fktn`）」：合并去重 **455 话**原作剧本（18,346 行，其中琴音本人台词 6,667 句）、**99 话**他人提及侧写剧本、**28 条**系统/通知语音、**71 条**世界书候选、**90 条** Few-shot 候选。

---

## 1. 不可妥协的核心红线

1. **100% 原作实据（Zero Fanfiction）**
   - 严禁采信同人作品、二创小说、玩家推测（Headcanon）或未经证实的论坛帖。
   - 严禁凭空编造原作台词、事件日期、人物关系或心理独白。
   - 所有事实与统计记录必须可追溯至 `corpus/<character_id>/sources.json` 中的 `source_id` 与具体 `source_ref`。
2. **日文原台词优先**
   - 剧本 CSV 中严格仅采信日文原文列 `text`（正则清洗 `<r\=...>...</r>` 注音标签并保留 `\n` 结构）。
   - `trans` 列（若存在）仅可存入 `zh_ref` 作辅助参考，**绝不可替代原作台词**，也不得把机翻或未校对译文当作角色口癖依据。
3. **评测防污染：故事级确定性 60/20/20 切分**
   - 按 `story_id` 的 SHA-256 哈希确定性分配 `train`（60%）/ `dev`（20%）/ `blind`（20%），严禁按单句随机打散。
   - 开发与调优阶段，`corpus/<id>/derived/` 与 `characters/<id>/` **严禁包含任何 `blind` 分区 `story_id`**。该约束由 `scripts/validate_assets.py` 机械强制拦截。
   - 只有在**全部测试与项目闭环完成后**，才允许执行 `--splits train,dev,blind` 将全部原作话数合入运行时 `canon_episodes.json`。
4. **他人提及隔离（Persona Profiling Only）**
   - 目标角色本人未出场、仅由其他角色提及的剧情（`mentions_by_others.jsonl`），经蒸馏后写入 `corpus/<id>/behavior/third_party_profile.jsonl`。
   - 强制标记 `"is_character_known": false` 与 `"usage": "persona_profiling_only"`——仅用于人物侧写与性格补全，**严禁写入角色本人已知记忆或世界书事实**。

---

## 2. 完整信源与检索站点注册表

### Tier 1A：游戏全量剧情/台词开源仓库（本地浅克隆至 `data/raw_sources/`）

> `data/` 已被 `.gitignore` 忽略，克隆的原始仓库不进入本仓库 Git 历史。

| 仓库 | 地址 | 目录与内容 | 数据契约 |
| :--- | :--- | :--- | :--- |
| **DreamGallery/Campus-Story** | https://github.com/DreamGallery/Campus-Story | `CSV/` 下含 `cidol` / `csprt` / `dear` / `event` / `live` / `other` / `pevent` / `pgrowth` / `pstory` / `unit` 共 4,098 话（另有对应 Aegisub `.ass` 字幕）。README 另附卡面 ID 对照索引（`vertesan/gakumasu-diff` 的 `SupportCard.yaml` 与 `IdolCard.yaml`）以及 B 站剧情翻译频道 `https://space.bilibili.com/2546078`（后者仅作中文实体参考，不作原作红线来源）。 | CSV 列：`id,name,text,trans`（取 `text`） |
| **imas-tools/gakuen-adapted-stories** | https://github.com/imas-tools/gakuen-adapted-stories | `data/adv/` 下含更细粒度目录分类：`gasha`、`pstep`、`pweek`、`presult`、`produce`、`startup`、`tutorial`、`cidol-*`、`csprt-*`、`dear`、`event`、`live`、`pevent`、`pgrowth`、`pstory`、`unit`。共 4,098 个 CSV，与 `Campus-Story` 按内容哈希合并去重。 | CSV 列：`id,name,text,trans`（取 `text`） |

#### 初星学园 14 位育成偶像代码对照表（截至 2.5 周年，含氷渡香名江）

| 代码 | 日文名 | 中文常用名 | 官方页 slug（示例） |
| :--- | :--- | :--- | :--- |
| `amao` | 有村麻央 | 有村麻央 | `mao` |
| `atbm` | 雨夜燕 | 雨夜燕 | `tsubame` |
| `fktn` | 藤田ことね | 藤田琴音 | `kotone` |
| `hmsz` | 秦谷美鈴 | 秦谷美铃 | `misuzu` |
| `hrnm` | 姫崎莉波 | 姬崎莉波 | `rinami` |
| `hski` | 花海咲季 | 花海咲季 | `saki` |
| `hume` | 花海佑芽 | 花海佑芽 | `ume` |
| `jsna` | 十王星南 | 十王星南 | `sena` |
| `kcna` | 倉本千奈 | 仓本千奈 | `china` |
| `kllj` | 葛城リーリヤ | 葛城莉莉娅 | `lilja` |
| `shro` | 篠澤広 | 筱泽广 | `hiro` |
| `ssmk` | 紫雲清夏 | 紫云清夏 | `sumika` |
| `ttmr` | 月村手毬 | 月村手毬 | `temari` |
| `hkne` | 氷渡香名江 | 冰渡香名江 | `kanae` |

常见 NPC / 系统代码：`nasr`（根緒亜紗里）、`jkno`（十王邦夫）、`trvo` / `trda` / `trvi`（各科训练师）、`krnh`、`andk`、`sson`、`sgka`、`ktko`、`cmmn`。
非育成/教职工官方页：学园长十王邦夫 `https://gakuen.idolmaster-official.jp/idol/kunio/`、根緒亜紗里 `https://gakuen.idolmaster-official.jp/idol/asari/`、放送部等团体 `/chara/<slug>/`（如 `/chara/housoubu/`）。**极月学园 4 人**（賀陽燐羽、藍井撫子、白草四音、白草月花）与 **100Pro 社长十王龍正（台词标签 `十王社長`）** 目前无独立 `/idol/` 页，须以 N.I.A / 个人剧情原文为准（严禁把 `十王社長` 挂到 `十王邦夫` 名下）。

#### 官网学校设定一手页（除 `/idol/` 外必须采集）

- `/introduction/`（学園長挨拶）、`/system/`（プロデューサー科介绍与课程カリキュラム）、`/media/`（学園案内・公式出版物索引）、`/road-to-a-plus/`（在校生向プロデュース建议）、`/asari/`（教えて！あさり先生 特別授業）。
- 本机直连 `gakuen.idolmaster-official.jp` 若出现 TLS 握手失败，可用公开阅读代理 `https://r.jina.ai/https://gakuen.idolmaster-official.jp/<path>` 抓取，并配合 `httpx.Client(trust_env=False)` 避开环境变量 `NO_PROXY` 中 `[::1]` 导致的端口解析异常。统一入口：`python scripts/fetch_official_pages.py`（缓存至 gitignored 的 `data/raw_sources/official_web/` 并写 provenance）。

### Tier 1B：主界面语音与资源清单工具（实测核验边界）

| 仓库 | 地址 | 实测结论与合规边界 |
| :--- | :--- | :--- |
| **AllenHeartcore/GkmasObjectManager** | https://github.com/AllenHeartcore/GkmasObjectManager | 经源码核验，该工具仅导出资源 manifest CSV（`CSV_COLUMNS = ["objectName", "md5", "name", "size", "state"]`）。其中 `home_cmmn` 与 `sud_vo_system_<code_id>` 指向 `.awb` 音频资源包，**不含**带 `Text`/`Subtitle` 字段的 Master DB 字幕表。严禁绕过认证探测线上游戏接口或违规解包。主界面/系统问候语料当前通过剧情仓库的 `startup` / `tutorial` / `gasha` / `pweek` / `live` 脚本 + SeesaaWiki 通知语音整理表补齐，并在 `sources.json` 如实标注 `reliability: "tooling_blocked"`。 |

### Tier 1C：六大官方一手检索地点

1. **官方角色介绍页**：`https://gakuen.idolmaster-official.jp/idol/<english_name>`（如 `/idol/kotone`、`/idol/saki`、`/idol/temari`）—— 提取 CV、生日、身高体重三围、血型、惯用手、出身地、兴趣、特长、公式介绍文。
2. **官方四格漫画**：`https://gakuen.idolmaster-official.jp/media/comics` —— 角色喜剧反应、校园日常梗、人际互动。
3. **官方连载漫画**：`学園アイドルマスター GOLD RUSH`（週刊少年チャンピオン，脚本 猪ノ谷言葉 / 作画 沖乃ゆう）—— 官网 `https://idolmaster-official.jp/` 配合 `dengekionline.com`、`k-manga.jp`、`cmoa.jp` 核验刊载与单行本剧情梗概及登场人物。
4. **官方歌曲与词曲/歌词信息**：`https://www.uta-net.com/`、`https://game8.jp/`、`https://hitkyoku.com/` —— Solo 曲、Unit/团体曲清单、词曲编人员与歌词主题。
5. **官方 PV 与 4K HDR Live MV**：YouTube `アイドルマスターチャンネル`（`https://www.youtube.com/`）—— 检索角色名 + `【学マス】` / `4K HDR` / `PV` 核验角色 PV 与演出曲目。
6. **游戏内全量剧本/台词**：由上述 Tier 1A 两座开源仓库全量提供（个人剧情、亲爱度剧情、培育剧情、P/S 卡面剧情、活动剧情、组合剧情、Live/启动/教学等）。

### Tier 2：二次交叉验证 Wiki（仅作索引与中文实体核对）

| 站点 | 用途 | 红线 |
| :--- | :--- | :--- |
| `https://seesaawiki.jp/gakumas/` | 档案表、亲爱度解锁条件、通知语音列表、公式四格索引、卡面列表 | 严禁把玩家评价/推测写入 `canon/` |
| `https://zh.moegirl.org.cn/` | 中文常用译名、班级/升学、Unit 成员名称核对 | 仅作中文实体与交叉核验 |
| `https://atwiki.jp/`、`https://wikiwiki.jp/` | 活动时间线、漫画卷数与卡面列表交叉核验 | 与 Tier 1 冲突时以 Tier 1 为准 |

### 2.5 共享世界知识包与角色知情视图（跨角色设定层）

剧情话数 RAG 解决“我经历过哪一话”，但**世界观规则、其他角色档案、组织关系**不能靠“某角色恰好开口了某话”来兜底。因此运行时新增一份跨角色共享的只读世界包和每角色的认知视图：

- `shared_canon/world_canon.json`（契约 `schemas/world_canon.schema.json`）：
  - `entities`：全局实体注册表（人物/学校/组织/组合/赛事术语/媒体分线）。`id` 固定唯一，`aliases` **严禁单字**（禁 `"初"`、`"燕"`），同一人物的中文译名/日文/常见异体（如 `根緒亜紗里`/`根绪亚纱里`/`根绪亚里纱`）归并到同一实体。
  - `facts`：原子事实。`fact_layer` 分 `world_rule`（公开制度规则）、`entity_bio`（设定/履历）、`profile_stat`（身高体重三围等官方档案数值）、`private_event`（私下事件）。每条必须有 `source_refs` 与 `verification_status`（`verified` 官方一手 / `derived_from_canon` 原剧本行号证据），禁止把 `secondary_wiki` 未经原文核验的猜测直接塞进共享包。
  - `relations`：带方向、带 `time_scope` 和 `continuity` 的关系边（家族世代、班级/社团归属、前组合成员等；身份随篇章变化时写明 `time_scope`，不要把 N.I.A 后转学/编入身份倒灌到初星篇）。
  - `events`：全局事件卡（不再以“目标角色是否开口”为入库门槛）。含 `speaker_names`、`participant_entity_ids`、`publicly_announced` 与 `split`。
- `characters/<id>/knowledge_view.json`（可选增强文件，契约 `schemas/knowledge_view.schema.json`；minimal 3 文件底线不变）：
  - `self_entity_id` 指向本人在实体表中的 `id`（引擎靠 `character_id` 或此字段定位自我，不写死角色 ID）。
  - `experienced_story_ids` 按**精确说话人标签**（拆分多人 `・＆&、,/／` 后精确相等，严禁子串）预计算。
  - `entity_views` 记录她对每个实体的 `familiarity`（`self/close/familiar/public_only/heard_only/unfamiliar`）、`relation_summary` 与 `allow_profile_stat`。例如琴音对氷渡香名江为 `heard_only` 且 `allow_profile_stat: false`：能自然回应“千奈身边那位女仆”，但不报三围、不编私下交情。
- **媒体连续性隔离**：`continuity` 枚举为 `game_main`（默认）、`manga_gold_rush`、`four_koma`、`collab`、`spinoff`。非 `game_main` 事实和 `lorebook` 条目只有在用户 query 明确提到对应媒体/人物（如 `GOLD RUSH`、`犬束`）或 custom flag 点亮时才检索，且注入时标注“非游戏本篇”，避免把漫画制作人犬束静紅的路线串成游戏制作人路线。
- **构建命令与本地高价值语料目录**：

  ```powershell
  python scripts/fetch_official_pages.py        # 抓取官网 /idol/ /system/ /introduction/ 等一手页（带缓存）
  python scripts/build_shared_canon.py          # 默认离线预览，不更新资产或缓存
  python scripts/build_shared_canon.py --offline # 显式离线预览，缓存缺失时终止
  ```

  本地剧本优先挖掘顺序：① `pstory` 下 **`world-explanation*.csv`**（亚纱里老师直接讲「初」定期公演的中间/最终试验、N.I.A 多校合办、H.I.F 新规则/課題曲/自由曲/`プリマステラ`）；② 主线 `unit/01-01`~`01-04` 全 66 话（即使目标角色未开口也进全局事件库，角色知情由 `experienced_story_ids` 过滤）；③ `tutorial`、`produce` 与含 `cmmn` 的公共课程脚本（严格剔除纯 UI/卡组选项行）；④ N.I.A / 极月学园关键词（`極月学園`、`賀陽`、`藍井`、`白草`、`SyngUp`、`100プロ`、`961プロ`）命中的高信号剧情；⑤ 全体 14 位育成偶像各自的 `cidol`/`dear` 本篇，而非只收目标角色提及片段。

---

## 3. 端到端 6 步标准作业流程（SOP）

以下 PowerShell 示例以新角色 `example_char`（代码 `<code>`，如 `hski`）为例。

### Step 1：浅克隆两座剧情仓库至 `data/raw_sources/`

```powershell
New-Item -ItemType Directory -Force -Path data/raw_sources | Out-Null
git clone --depth 1 https://github.com/DreamGallery/Campus-Story.git data/raw_sources/Campus-Story
git clone --depth 1 https://github.com/imas-tools/gakuen-adapted-stories.git data/raw_sources/gakuen-adapted-stories
```

### Step 2：六大官方/Wiki 站点检索建档

在 `corpus/<character_id>/` 创建并按 [corpus_record.schema.json](../schemas/corpus_record.schema.json) 填写：
- `sources.json`：登记本角色实际采信的每个来源、`url_or_repo`、`commit_or_date`、`reliability`。
- `canon/identity.jsonl`：官方档案基础事实。
- `canon/world_facts.jsonl`：官方世界观、漫画、歌曲/PV/Unit 等已核实事实。

### Step 3：运行 `scripts/import_corpus.py` 全量合并、切分与实证挖掘

```powershell
python scripts/import_corpus.py `
  --character-id <character_id> `
  --character-code <code> `
  --speaker-aliases "<精确说话人别名1>,<精确说话人别名2>" `
  --mention-keywords "<他人在台词中提及该角色用的关键词>" `
  --output-dir corpus/<character_id>
```

产出目录：`canon/timeline.jsonl`、`canon/relationships_mined.jsonl`、`dialogue/story_lines_all.jsonl`、`dialogue/stories_full.jsonl`、`dialogue/mentions_by_others.jsonl`、`dialogue/multi_turn_scenes.jsonl`、`dialogue/home_voices.jsonl`、`behavior/speech_patterns_mined.jsonl`、`behavior/emotional_scenes_mined.jsonl` 与 `manifest.json`。

> **新角色扩展提示**：`scripts/import_corpus.py` 中的 `DEFAULT_SPEECH_PATTERNS` 与 `DEFAULT_TOPIC_AXES` 目前包含针对标杆角色的词表；为新角色做精细行为统计时，按需在脚本中配置或扩展对应人称、口癖与情绪轴正则（保持 `backend/engine/` 零角色硬编码）。

### Step 4：异步断点续传蒸馏完整剧本与第三方侧写

需要根目录 `.env` 配置 `DEEPSEEK_API_KEY`（开发与调优期严格仅传入 `--splits train`）：

```powershell
python scripts/distill_canon_episodes.py `
  --character-id <character_id> `
  --corpus-dir corpus/<character_id> `
  --mode all `
  --splits train `
  --concurrency 8
```

产出：
- `characters/<character_id>/canon_episodes.json`（仅含 `train` 分区，供 Layer 2 只读 `CanonStoryRetriever` 检索）
- `corpus/<character_id>/derived/canon_episodes_distilled.jsonl`（断点续传检查点）
- `corpus/<character_id>/behavior/third_party_profile.jsonl`（强制 `is_character_known: false`）

### Step 5：预览候选并按目标审查

以下四个脚本默认只预览（等同 `--dry-run`）。`--output-dir` 导出至仓库外的空目录并保留相对路径。仅在审批通过后使用 `--apply` 写回仓库。这三种模式互斥。命令行开关不代替角色内容授权。

| 脚本 | 目标及保护 |
|---|---|
| `build_voice_anchors.py` | 默认预览琴音锚点。写入必须明确选择 `--target anchors`、`--target kotone-card` 或 `--target mao-card` 之一。卡片打印逐行差异，注意版本和既有手工修改。 |
| `build_shared_canon.py` | 世界包、两份知识视图、摘要整组预检。默认离线。`--online` 仅与导出或写入配合，可能计费并更新独立缓存，需事先批准。 |
| `build_derived_and_evals.py` | 默认 `--target derived` 仅含两份派生候选、两份行为数据和 manifest。开发集需 `--target dev --allow-evals`，盲集需 `--target blind --allow-evals --allow-blind`。每次仅处理一组。 |
| `build_canon_scenes.py` | `--character <id>` 指定角色。比对父剧情、权限、源窗口和逐句原文、译文、说话人。写回仅支持标准输入和目标路径，自定义导出请用 `--output-dir`。 |

```powershell
python scripts/build_derived_and_evals.py --character-id <character_id> --target derived --dry-run
```

各组先暂存全部候选，检查输出列表和内容格式，写入前复核目标是否被修改。逐文件替换遇到异常会逆序恢复已写文件。若有并发修改导致无法恢复，按报错路径人工复核。跨文件不保证断电原子性，操作期间请避免并发构建。

随后对照 `corpus/<character_id>/behavior/` 实证词频与 `third_party_profile.jsonl`，人工精修：
- `characters/<character_id>/character_card.json`（校准人称、口癖频率、篇幅、关系阶段称呼与 Few-shot）
- `characters/<character_id>/lorebook.json`（高纯度阶段/Flag 门控词条）
- `characters/<character_id>/initial_state.json`（确保初始活动中性、无强锚定道具词）

### Step 6：验收门控 & 闭环后全量合入

日常开发与提测前必须运行：

```powershell
python scripts/gate.py
```

`validate_assets.py` 会自动执行 **blind 分区防泄露检查**（若 `derived/` 或 `characters/` 中出现任意 `blind` `story_id` 将直接报错）。

**项目全部测试正式闭环后**（如 Phase 5 收口后），方可执行以下一键全量合入命令，将 `dev` 与 `blind` 剧本全部纳入运行时知识库：

```powershell
python scripts/distill_canon_episodes.py `
  --character-id <character_id> `
  --corpus-dir corpus/<character_id> `
  --mode episodes `
  --splits train,dev,blind `
  --concurrency 8
```

---

## 4. 实测总结的 6 条高频避坑清单

1. **严禁子串匹配说话人**：直接写 `'ことね' in speaker` 会把 `ことねの妹`、`ことねの妹たち`、`ことねの妹（の真似）`、`ことねの脳内イメージ`、`ことねファン`、`脳内のことね` 误判为本人台词。必须先按 `・＆&、,/／` 拆分多人说话人，再做**精确别名匹配**。
2. **过滤空占位 CSV**：部分仓库目录（如 `gasha/continuous/<code>-01..06.csv`）仅含 `info` / `译者` 元行而无有效台词 `text`，合并统计时必须剔除。
3. **清洗注音标签但保留原句**：日文 `text` 字段含 `<r\=...>...</r>` 注音标签，须正则剥离标签仅留正文；严禁使用 `trans` 列替代日文原文。
4. **用实证统计纠正刻板印象**：不要凭印象把口癖写进角色卡。例如藤田琴音原作实证显示 `私`/`わたし` 频次远高于 `あたし`，而 `世界一`/`ふへへ`/`お金` 均属低频词——角色卡与 Few-shot 必须贴近真实分布，避免模型复读标签。
5. **`initial_state.json` 必须去强锚定**：初始 `activity` 严禁写入高辨识度道具词（如早期 `"一边擦汗一边翻看兼职排班表"` 导致模型每会话第 1 轮起反复提起「排班表」），应改为 `"正准备休息一会儿"` 这类中性日常状态。
6. **未入库剧情细节严禁自由发挥**：在 `dialogue_generator.md` 中明确要求模型仅基于注入上下文与 `canon_episodes` 命中结果回忆剧情；未命中时坦率表达「记不太清」，绝不编造细节。
