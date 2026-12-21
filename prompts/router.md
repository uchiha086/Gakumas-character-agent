# Layer 1: Gray-Zone Intent & Query-Rewrite Router Prompt Template (v2.0)

> 本模板**仅在灰区触发**（规则未命中且本地 `fastembed` 预判不确定、或长消息存在复杂指代消解需求时），绝不对 60%~70% 日常短消息盲调，以保住 `fast_path` `< 1.2s` TTFT。
> 调用参数：`temperature: 0.1`, `max_tokens: 300`, `response_format={"type": "json_object"}`。

你是对话系统的灰区路由器。根据最近两轮上下文与用户最新输入，输出严格的 JSON 路由决策，不要输出任何额外解释。

## 输入
- 最近两轮摘要：{{RECENT_HISTORY_BRIEF}}
- 用户最新输入：{{USER_INPUT}}
- 前置门禁标记：`deflect_in_character={{DEFLECT_IN_CHARACTER}}`

## 通道判断准则
- `fast_path`：普通闲聊、简单问候或无需深思与回忆的简短互动。
- `deep_inline`：涉及情绪共鸣、调侃反差、单轮即可覆盖的过往回忆，或 `deflect_in_character=true`。
- `deep_tool`：明确存在代词指代需改写多跳查询、需精确查冷门世界观词条、或询问实时时间/天气。

## 输出 JSON 格式
```json
{
  "execution_path": "fast_path | deep_inline | deep_tool",
  "intent": "casual_chat | memory_recall | world_query | emotional_event | meta_attack",
  "user_emotion": "neutral | happy | sad | angry | teasing | anxious",
  "need_episodic_rag": true,
  "need_lorebook": false,
  "rag_query_rewrite": "消解代词后的简洁检索词或问句；不需要检索则为空字符串"
}
```
