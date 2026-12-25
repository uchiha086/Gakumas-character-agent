# QQ Bot 适配与实时调试控制台指南（`bot` 分支）

本分支位于桌面 `QQbot/` 目录，在不改动 `backend/engine/` 4 层契约的前提下，新增了官方 **QQ 开放平台 WebSocket 适配层** 与 **实时开发调试观察台**。

### 视觉匹配资源

可选的本地视觉匹配读取 `shared_canon/visual_profiles.json`、`data/models/clip_visual_q8.onnx` 和 `data/models/gakumas_reference.npz`。参考图片位于 `data/models/gakumas_reference/`。索引中的角色顺序必须与档案一致，命中仅作为候选提示。生成脚本 `scripts/build_visual_index.py` 会写入本地索引，带 `--download` 时还会访问外部来源。普通安装和门控不要求重建这些资产。

## 1. 已锁定的设计选择
- **群聊会话隔离**：默认 `per_user`（`qq_grp_{group_openid}_{member_openid}`），防止群友串记忆或互刷好感；如需全群共享上下文，可将 `QQ_GROUP_SESSION_SCOPE` 改为 `shared_group`。
- **同会话并发策略**：**每会话有界串行队列**（`QQ_SESSION_MAX_QUEUE_DEPTH=2`），严格 FIFO 顺序处理并统计 `queue_wait_ms`；队满时立即回一条戏内提示并记录 `overflow`。
- **运行架构**：进程内直连 `TurnOrchestrator`（共享 SQLite WAL 与 FIFO 异步队列，严格单进程）。
- **被动回复与安全**：自动剥离 `@机器人`、`<thought>`、`[expr:...]` 与内部标签；长回复分段并递增 `msg_seq`；发送前检查被动回复 TTL（默认 `270s`）与独立 QQ 风控词表（命中自动降级为角色 `moderation_fallback_lines`）。

## 2. 安装与 `.env` 配置

```powershell
# 在 C:\Users\user\Desktop\QQbot 目录下执行
pip install -e ".[backend,qq,dev]"
Copy-Item .env.example .env
```

在 `.env` 中填入：
- `DEEPSEEK_API_KEY`（真实对话必填）
- `QQ_BOT_APPID` 与 `QQ_BOT_SECRET`（从 [QQ 开放平台](https://q.qq.com/) 机器人后台获取）
- 可选：`QQ_SAFETY_WORDS_FILE`（纯文本路径，每行一个敏感词，支持 `re:正则表达式`，`#` 注释；可在控制台一键热重载）
- 可选（推荐开启）：唯一制作人身份锁
  - `QQ_OWNER_LOCK_ENABLED=true`（默认开启；非 Owner 用户从 Prompt 动态尾部 + Layer 4 状态门禁双层锁死为纯聊天模式，严禁被称呼为制作人，也无法推进好感、阶段、里程碑或 Flag）
  - `QQ_OWNER_OPENIDS=openid1,openid2`（支持填多个 `user_openid` / `member_openid`，也可直接在控制台「群聊与成员状态」一键设为制作人，持久化于 `data/qq_aliases.json`）
  - `QQ_OWNER_ROLE_TITLE=制作人`
  - `QQ_NON_OWNER_LONG_TERM_MEMORY=true`（是否允许为非制作人记录普通闲聊的轻量记忆；无论真假，里程碑/好感/关系阶段始终锁定）

## 3. 启动命令

### 3.0 Windows 一键启动（推荐）
直接双击仓库根目录的 **`start_qq_bot.bat`**：
- 自动检测安装了依赖的 Python 环境并校验 `.env`；
- 在同一进程中启动 **P2–P4.5 全栈引擎（Hybrid / Canon / Style RAG + 独立 Jieba）** + **QQ WebSocket 网关** + **实时观察台**；
- 就绪后自动打开浏览器 `http://127.0.0.1:8088`。
- 离线体验控制台：`start_qq_bot.bat --mock`（无需 QQ 凭据和 API Key）。
- 如需启动主项目网页调试台（前后端分离聊天 UI）：双击 `start_dev.bat`。

### 3.1 离线体验与压测（命令行）
```powershell
python -m backend.qq_bot --mock --console-port 8088 --open-browser
```
打开浏览器访问 `http://127.0.0.1:8088`，即可使用右侧**交互模拟器**发送群聊 `@` / 私聊 / 斜杠指令 / **连发 4 条压测串行队列与溢出**。

### 3.2 接入真实 QQ 开放平台 WebSocket（命令行）
```powershell
python -m backend.qq_bot --console-port 8088 --open-browser
```
- 同时启动 QQ 官方 WebSocket 网关监听（`C2C_MESSAGE_CREATE` + `GROUP_AT_MESSAGE_CREATE`、`QQ_BOT_SANDBOX` 已正确传递）与实时观察台 `http://127.0.0.1:8088`。
- 如需无控制台静默运行，加 `--no-console`。

## 4. 机器人斜杠指令
| 指令 | 说明 |
| :--- | :--- |
| `/help` | 查看指令说明 |
| `/characters` | 列出当前可用角色 |
| `/switch <角色ID或名称>` | 切换当前会话绑定的角色并重置该会话 |
| `/reset` | 重置当前会话记忆与状态 |
| `/status` | 查看当前角色、轮次、关系阶段、好感与心情 |

## 5. 控制台观测指标说明
- **总调用（群 / 私 / 指令）**：实时区分流量来源；
- **运行中 / 排队中 / 溢出 / 超时**：监控群聊突发拥塞与被动回复 TTL 损耗；
- **Prefix Cache 命中率 & Token 损耗**：实时统计 `prompt_cache_hit_tokens`、`cache_miss`、`completion_tokens`；
- **平均 / P95 总耗时、排队等待 `queue_wait_ms`、可见 `visible_ttft_ms`**；
- **门禁与风控**：越狱偏转、流式门禁重试、Stage 3 尾句替换、QQ 平台二次敏感词拦截及触发规则；
- **单条调用展开详情**：完整 `session_id`、`group_openid`、`actor_openid`、`msg_id`、已剥离 `<thought>` 字数、表情标签、Lorebook 命中与分段数 `msg_seq`。

## 6. QQ 开放平台后台准备清单
1. 登录 [QQ 开放平台](https://q.qq.com/) 完成个人实名认证并创建机器人，取得 `AppID` 与 `AppSecret`。
2. 在「开发设置」将事件接收方式设为 **WebSocket**。
3. 添加自己或测试群到沙箱/白名单，在手机 QQ 群设置中开启机器人权限（默认仅 `@`）。
4. 确保运行机器常驻联网且可访问 `api.bot.qq.com` 与 `api.deepseek.com`。
