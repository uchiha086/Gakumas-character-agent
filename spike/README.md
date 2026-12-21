# Phase 0A CLI Technical Spike (`spike/`)

> 本目录仅用于 **Phase 0A 技术探针**（验证真实物理边界后回填 `configs/pipeline.config.yaml`），**严禁被 `backend/engine/` 导入**。
>
> 测试角色草案：**藤田琴音**（《学园偶像大师》初星学园，`source_culture: "ja"`、`output_language: "zh"` 中文主输出）。

## 1. 环境准备

1. 复制环境模板并填入 DeepSeek Key（`.env` 已被 `.gitignore` 忽略，不会被提交）：
   ```powershell
   Copy-Item .env.example .env
   # 编辑 .env，填入真实 DEEPSEEK_API_KEY
   ```
2. （可选，跑真实 RAG 探针时需要）安装 `spike` 可选依赖组：
   ```powershell
   pip install -e ".[spike]"
   ```
3. （可选，国内环境下载 `BAAI/bge-small-zh-v1.5` 加速）在 `.env` 中取消注释或临时设置：
   ```powershell
   $env:HF_ENDPOINT = "https://hf-mirror.com"
   ```
   模型默认缓存在 `./data/models`（已被 `.gitignore` 忽略）。

## 2. 离线自检（无需 Key / 无需联网）

```powershell
python spike/llm_probe.py --dry-run
python spike/rag_probe.py --dry-run
```

验证内容：
- 日语整句漂移 / 括号旁白 / AI 腔检测器（确保普通中文括号补充说明不误杀）；
- 18 轮 Prefix Cache 前缀冻结审计（Layout B vs 反模式 Layout A + Block Eviction 16→8 冻结）；
- 6 条跨 Chunk 流式解析与缓冲门禁向量（含 `fast_path` 静默剥离偶发 `<thought>`、200 字截断、非法 `[expr:...]` 回退 `neutral`、放流前拦截 AI 腔）；
- RAG 30 条记忆 × 20 条查询引用完整性、BGE Query/Document 前缀不变量与内存 SQLite FTS5 冒烟。

## 3. 实测命令（补齐 Key 与依赖后执行）

```powershell
# 1) LLM 采样 / Prefix Cache / TTFT 全部实测（推荐先跑 10 轮控制成本）
python spike/llm_probe.py --experiment all --turns 10 --save-json data/spike_llm_report.json

# 单独重跑 18 轮 Prefix Cache 对比
python spike/llm_probe.py --experiment cache --turns 18

# 2) RAG 余弦分布与 RRF 阈值扫描（每角色独立 jieba.Tokenizer() + asyncio.to_thread）
python spike/rag_probe.py --save-json data/spike_rag_report.json
```

## 4. 实测数据记录表（2026-12-22 实测回填）

### 4.1 采样参数对比（`deepseek-chat`）
| Temperature | 干净轮次 | 日语整句漂移 | 动作旁白 | AI 腔 | 合法 `[expr]` | 主观活人感备注 |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `1.0` | `6/6` | `0` | `0` | `0` | `6/6` | 稳健但略规整 |
| **`1.2`** | **`6/6`** | **`0`** | **`0`** | **`0`** | **`6/6`** | **首选**：口语鲜活，偶发点缀「世界一可愛い」不漂移 |
| `1.3` | `6/6` | `0` | `0` | `0` | `6/6` | 更有梗，长聊偶发句式跳跃 |

### 4.2 Prefix Cache 与 Token 估算校准
| 布局 | `prompt_tokens` | `prompt_cache_hit_tokens` | 命中率 | `actual / est (cjk_0.85_en_0.35)` |
| :--- | ---: | ---: | ---: | ---: |
| Layout A（10 轮前置） | `10222` | `6400` | `62.6%` | `0.888` |
| Layout B（10 轮冻结） | `11256` | `7424` | `66.0%` | `0.904` |
| Layout A（18 轮前置） | `22397` | `11520` | `51.4%` | `0.892` |
| **Layout B（18 轮冻结）** | **`24659`** | **`17920`** | **`72.7%`** | **`0.903`** |

### 4.3 流式 TTFT（16 字缓冲门禁）
| 通道 | `raw_ttft_ms` | `visible_ttft_ms` | 是否需调整 `min_body_chars` |
| :--- | ---: | ---: | :--- |
| `fast_path` | `644.6 ms` (`170.9~1472.8`) | `769.9 ms` (`305.4~1631.4`) | 保持 `16`（仅增 ~125ms） |
| `deep_inline` | `185.0 ms` (`159.3~198.7`) | `518.2 ms` (`495.6~551.8`) | 保持 `16`（`<thought>` 32~44 字仅增 ~330ms） |

### 4.4 BGE-small-zh-v1.5 余弦分布与阈值扫描
- Recall 正样本 `expected_doc` 余弦：`min=0.4155` / `P10=0.4954` / `median=0.5931` / `max=0.7010`（9/10 条纯向量 Top-1）
- Casual 闲聊负样本 `top-1` 余弦：`median=0.3867` / `P90=0.4355` / `P95=0.4379` / `max=0.4403`
- 推荐 `min_semantic_similarity`: **`0.52`**、`bm25_min_cosine_floor`: **`0.45`**（实测 `Recall@4 = 9/10 (90%)`、`Casual FP = 0/10 (0%)`）
- 后续改进项：Phase 2 FTS5 查询侧需过滤高频中文停用词（如“的/你/在/了/啊”），避免闲聊触发无效 BM25 命中。

## 5. 回填 `configs/pipeline.config.yaml` 清单
- [x] `sampling.dialogue_generator.temperature` (`1.2`)
- [x] `pipeline.target_fast_path_ttft_ms` (`1200`) / `target_deep_inline_ttft_ms` (`1600`)
- [x] `post_gate.streaming_buffer_gate.min_body_chars` (`16`) / `min_chars_on_delimiter` (`10`)
- [x] `context_budget.token_estimator` (`cjk_0.85_en_0.35`, `actual/est = 0.903`)
- [x] `routing.local_embedding_escalation.memory_top1_threshold` (`0.52`)
- [x] `context_budget.episodic_rag.min_semantic_similarity` (`0.52`) / `bm25_min_cosine_floor` (`0.45`)
