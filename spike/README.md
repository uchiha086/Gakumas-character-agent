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

## 4. 实测数据记录表（跑完后填入）

### 4.1 采样参数对比（`deepseek-chat`）
| Temperature | 干净轮次 | 日语整句漂移 | 动作旁白 | AI 腔 | 合法 `[expr]` | 主观活人感备注 |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `1.0` | - | - | - | - | - | 待测 |
| `1.2` | - | - | - | - | - | 待测 |
| `1.3` | - | - | - | - | - | 待测 |

### 4.2 Prefix Cache 与 Token 估算校准
| 布局 | `prompt_tokens` | `prompt_cache_hit_tokens` | 命中率 | `actual / est (cjk_0.85_en_0.35)` |
| :--- | ---: | ---: | ---: | ---: |
| Layout A（反模式前置） | - | - | - | - |
| Layout B（v2.1 冻结尾部） | - | - | - | - |

### 4.3 流式 TTFT（16 字缓冲门禁）
| 通道 | `raw_ttft_ms` | `visible_ttft_ms` | 是否需调整 `min_body_chars` |
| :--- | ---: | ---: | :--- |
| `fast_path` | - | - | 待测 |
| `deep_inline` | - | - | 待测 |

### 4.4 BGE-small-zh-v1.5 余弦分布与阈值扫描
- Recall 正样本 `expected_doc` 余弦：`min=_` / `P10=_` / `median=_` / `max=_`
- Casual 闲聊负样本 `top-1` 余弦：`median=_` / `P90=_` / `P95=_` / `max=_`
- 推荐 `min_semantic_similarity`：`_`（目标：`Recall@4 >= 85%` 且 `Casual FP <= 5%`）

## 5. 回填 `configs/pipeline.config.yaml` 清单
- [ ] `sampling.dialogue_generator.temperature`
- [ ] `pipeline.target_fast_path_ttft_ms` / `target_deep_inline_ttft_ms`
- [ ] `post_gate.streaming_buffer_gate.min_body_chars` / `min_chars_on_delimiter`
- [ ] `context_budget.token_estimator`（依据 `actual / est` 校准）
- [ ] `routing.local_embedding_escalation.memory_top1_threshold`
- [ ] `context_budget.episodic_rag.min_semantic_similarity` / `bm25_min_cosine_floor`
