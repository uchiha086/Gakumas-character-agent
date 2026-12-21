# Anime Character Agent Framework

一个**与编程语言无关、与具体角色无关**的动漫角色对话智能体框架骨架。
采用「**四层编排 + 前后硬门禁 + 混合 RAG + 受限 Agent Loop + 异步记忆落盘**」的通用 Agent 工程范式，专门针对角色扮演（Roleplay）场景的低延迟、防 OOC（不出戏）与长期记忆需求进行了裁剪。

## 核心文档

- 完整架构与设计思路见：[docs/ARCHITECTURE.md](./docs/ARCHITECTURE.md)

## 目录结构

```text
anime-character-agent/
├── README.md                          # 项目总览
├── docs/
│   └── ARCHITECTURE.md                # 核心架构设计文档（分层编排、硬门禁、RAG、Agent Loop）
├── schemas/                           # 语言无关的数据契约（JSON Schema）
│   ├── character_card.schema.json     # 角色卡契约（人设、口癖、范例、禁忌）
│   ├── character_state.schema.json    # 动态状态机契约（心情、好感度、场景、纠偏锚点）
│   ├── memory_item.schema.json        # 情景记忆与世界书条目契约
│   └── turn_trace.schema.json         # 单轮对话可观测性 Trace 契约
├── configs/                           # 管线与硬门禁配置模板
│   ├── pipeline.config.yaml           # 编排参数、Token 预算、RAG 阈值、Loop 步数上限
│   └── gates.rules.yaml               # 确定性硬门禁规则（防注入、去 AI 味、格式/长度校验）
├── prompts/                           # 角色无关的模块化 Prompt 模板
│   ├── router.md                      # Layer 1：意图与情绪路由
│   ├── inner_monologue.md             # Layer 3：隐藏内心独白与工具调用决策
│   ├── dialogue_generator.md          # Layer 3：最终角色台词生成
│   ├── critic_gate.md                 # Layer 4：可选 OOC 质量评审门禁
│   └── memory_extractor.md            # Layer 4：异步记忆抽取与状态结算
├── templates/                         # 新增角色/世界观的空白模板
│   ├── character_card.template.json
│   ├── lorebook.template.json
│   └── initial_state.template.json
├── src/                               # 分层模块骨架与接口契约（暂不绑定具体语言）
│   ├── layer1_perception/             # 感知、前置硬门禁、意图路由
│   ├── layer2_context_rag/            # 混合 RAG 与上下文编排器
│   ├── layer3_agent_loop/             # 受限 Agent Loop 与工具注册表
│   ├── layer4_post_gate/              # 输出硬门禁、重试控制与异步落盘
│   └── shared/                        # LLM 适配层、存储适配层、Trace 追踪器
└── evals/                             # OOC、门禁与 RAG 评测集占位
```

## 后续落地步骤建议

1. **选定实现语言**：基于 `schemas/` 和 `src/*/README.md` 中的接口契约，在 Python（FastAPI/Pydantic）或 TypeScript（Node/Zod）中落地代码。
2. **填入第一个角色**：复制 `templates/` 下的模板，填写角色卡、世界书与初始状态。
3. **接通最小闭环**：先跑通 `Layer 1 规则门禁 -> Layer 2 基础上下文 -> Layer 3 单步生成 -> Layer 4 规则门禁 + Trace 记录`，再逐步开启向量 RAG、工具调用、Critic 门禁和多模态（立绘/TTS）。
