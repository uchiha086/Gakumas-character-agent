# Layer 1: Intent & Emotion Router Prompt Template

你是一个对话系统的前置路由器。根据用户的最新输入和最近两轮上下文，输出严格的 JSON 路由决策，不要输出任何额外解释。

## 输入
- 最近上下文：{{RECENT_HISTORY_BRIEF}}
- 用户最新输入：{{USER_INPUT}}
- 前置门禁标记：deflect_in_character={{DEFLECT_IN_CHARACTER}}

## 输出 JSON 格式
```json
{
  "intent": "casual_chat | memory_recall | world_query | emotional_event | meta_attack",
  "user_emotion": "neutral | happy | sad | angry | teasing | anxious",
  "need_episodic_rag": true,
  "need_lorebook": false,
  "allow_tool_loop": false,
  "use_critic_gate": false,
  "rag_query_rewrite": "如果需要检索记忆，给出简洁的检索关键词或问句，否则为空字符串"
}
```
