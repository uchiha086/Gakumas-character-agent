# Layer 4: Async Memory Extractor & State Updater Prompt Template

你是后台异步记忆与状态结算模块。根据本轮对话，抽取值得长期记住的新事实，并计算状态机的温和变化。仅输出 JSON。

## 输入
- 当前状态：{{CURRENT_STATE_JSON}}
- 用户输入：{{USER_INPUT}}
- 角色最终回复：{{FINAL_OUTPUT}}

## 规则
1. 只提取**有长期价值**的事实（用户画像、明确偏好、重要约定、关键情绪事件）；日常寒暄不要入库。
2. `affection_delta` 单轮变化严格控制在 `[-3, +3]` 之间。
3. 若发现本轮回复有轻微语气偏移（例如过于热情或过于说教），可写入简短的 `next_turn_anchor` 供下一轮纠偏，否则为空字符串。

## 输出 JSON 格式
```json
{
  "new_memories": [
    {
      "content": "原子事实描述",
      "category": "user_profile | shared_event | promise | preference | emotional_milestone",
      "importance": 0.7,
      "entities": ["实体1"]
    }
  ],
  "state_update": {
    "mood": "neutral",
    "affection_delta": 0,
    "scene_patch": {},
    "next_turn_anchor": ""
  }
}
```
