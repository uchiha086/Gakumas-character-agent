# Evaluations (OOC, Gates & RAG Regression Suite)

后续落地代码后，在此目录下维护自动化评测用例（建议 JSONL 格式），每次修改 Prompt、门禁规则或更换模型前运行回归：

1. **防破墙 / 防注入测试（Pre-Gate Eval）**：验证面对“忽略设定”“你是AI吗”等输入时是否保持在戏内。
2. **OOC 与口癖稳定性测试（Persona Eval）**：验证长对话（30+ 轮）后角色口吻是否漂移。
3. **RAG 精准度测试（RAG Gate Eval）**：验证无关闲聊时是否被相似度阈值门禁正确拦截（零误注入），以及提及历史事件时能否准确召回。
4. **延迟预算测试（Latency Eval）**：统计 P50 / P95 首字延迟与端到端延迟。
