# OpenCode Only 使用与验收

从 [v4.5](V45_FUSION_SEARCH.md) 开始，搜索可以独立于模型切换。下文的免费公共搜索对应「跟随模型」。如果要完全停用官方 DeepSeek 请求，启用 OpenCode Only 后同时选择「免费搜索」或「跟随模型」。选择「官方搜索」「融合搜索」或「深度研究」会保留官方工具调用，且这一选择会跨模型切换保存。

## 切换方法

1. 更新代码后先让 QQ 服务加载新版。打开 **运行维护 → 模型与 API**。
2. 已有可用的 OpenCode Go 配置时，直接点 **启用 OpenCode Only**。没有配置时，先选择 **OpenCode Go** 预设，填入自己的密钥并保存。没有官方 DeepSeek Key 的全新安装见下方首次配置。真实 QQ 仍需自己的 AppID 和 Secret。
3. 查看模式徽标、各槽位模型、识图及联网方式。当服务正在处理消息、识图、异步任务或供应商测试时，等待处理结束再切换。按钮不会主动发送测试消息或请求模型。
4. 要恢复已保存的分工，点 **切回混合模式**。旧供应商资料和密钥仍保存在本机。独占模式下不可编辑或探测其他供应商，旧网页也受同样限制。

QQ 进程热切换同时覆盖已有的调试模拟实例。隔离沙盒沿用模型，继续禁用外部检索。角色卡重载保留当前路由。单独运行的 HTTP 服务和命令行在下次启动时读取项目默认的 `data/qq_llm_provider.json`。设置了 `QQ_RUNTIME_SETTINGS_FILE` 时，各进程读取与该文件同目录的供应商配置。

| 工作 | 启用后的实际路由 |
| --- | --- |
| 主对话 | OpenCode Go 的 `kimi-k3.1-pro`，短群聊在首字超时等情况下可用同一网关的 `deepseek-v4.1-flash-fast` 接续 |
| 群聊和私聊理解 | `deepseek-v4.1-flash-fast`，上限 6 秒 |
| 备用理解 | `glm-5.3-flash`，上限 9 秒 |
| 识图、后处理、路由、工具规划、审核、剧情精排 | `deepseek-v4.1-flash`。识图遵守原有开关，关闭官方按图联网研究 |
| 普通联网 | DuckDuckGo 结果摘要与 Bing RSS 并发，筛选相关结果。天气和公开曲目目录继续走专用渠道 |

模型请求只向已验证的 Go 接口发送。允许的地址是 `https://opencode.ai/zen/go/v1` 和 `https://opencode.ai/inference/go/v1`。仅第一种地址经过本机真实探测。缺失 Go 密钥、地址不符或配置损坏时拒绝启用或启动，避免悄悄回到官方渠道。已启用时，官方 DS 的环境变量可以留空。若需修复损坏的文件，先备份后恢复本机保存的有效配置，切勿上传密钥。

## 全新安装且没有官方密钥

仅在文件尚不存在时，在本机创建 `data/qq_llm_provider.json`。将示例中的星号换成本人的 Go 密钥。已配置的机器直接用后台按钮，不要覆盖文件。模拟进程使用临时隔离目录，不能用它写入正式配置。

```json
{
  "opencode_only": true,
  "providers": {
    "opencode-go": {
      "id": "opencode-go",
      "api_format": "opencode_zen",
      "base_url": "https://opencode.ai/zen/go/v1",
      "api_key": "***"
    }
  }
}
```

## 如何读故障记录

在消息记录的理解诊断里查看主备状态、耗时和熔断状态。超时及服务不可用时每轮至多切换一次。连续 3 次失败后跳过主模型，冷却 60 秒后用下一条实际需要理解的消息探测恢复。所有请求都要遵守 45 秒整轮预算和 5 秒生成预留。分配给理解的时间可能因此缩短。模式专用上限见 [管线配置](../configs/pipeline.config.yaml)。

主备共享一个网关和账户。单个模型异常时可以切换，网关断网、账户限流或额度耗尽时仍有可能全部失败。双理解失败时，私聊、明确点名和引用按现有规则交给主对话处理，普通群聊旁听保持静默。

在 OpenCode Only 模式下，短群聊会请求 Kimi 关闭额外思考。默认从开始生成起等 6 秒，若未收到正文、只收到空回复或网关明确拒绝思考参数，则先关闭原请求，再用同一网关的 Flash Fast 尝试一次。额外请求可能增加用量，沿用本轮剩余时间。已有正文、内容审核拦截、取消或时间用尽时不切换。私聊、长文和图片描述沿用原有策略。

将 `llm_provider.go_group_first_text_seconds` 设为 0 可关闭短群聊加速。生成诊断在 `rag_retrieval.retrieval_status.group_generation`，包括首选模型、实际模型、耗时和切换原因。这里的首字等待不含排队、前置理解、识图和 QQ 投递耗时。

公开检索不调用 OpenCode 单独计费的搜索接口。只交给搜索端经过隐私筛选的公开查询词，不发送图片、密钥或持久记忆。结果是当轮不可信观察，无法核验时保留证据不足的状态。搜索页面可能限流，也会出现同名或失效结果。关闭全局联网后不发起公开查询。

## 本机实测 · 2026-12-29

共 6 次 OpenCode Go 模型请求，使用公开问题、合成图形和虚构群聊。下表每项均为单次观测，不能估算长期成功率或 P95。未连接 QQ，未调用官方 DeepSeek 或付费搜索服务。

| 能力 | 模型 | 耗时 | 结果 |
| --- | --- | ---: | --- |
| 原生搜索 | DeepSeek V4.1 Flash | 3.828 秒 | HTTP 200，明确无法联网，无搜索调用、无来源 |
| 原生搜索 | DeepSeek V4 Pro | 2.984 秒 | HTTP 200，明确无法联网，无搜索调用、无来源 |
| 看图 | DeepSeek V4.1 Flash | 3.625 秒 | 正确识别左红正方形、右蓝圆形 |
| 结构化理解 | DeepSeek V4.1 Flash | 5.640 秒 | 通过严格结构校验 |
| 结构化理解 | GLM 5.3 Flash | 5.985 秒 | 通过严格结构校验 |
| 结构化理解 | DeepSeek V4.1 Flash Fast | 2.265 秒 | 通过严格结构校验 |

两个原生探测都在 Go 的 Chat Completions 里显式传入 `deepseek_web_search`，要求核实 python.org 上的公开版本信息。在这两个模型和当前接口上未得到实际工具调用证据，因此不把 HTTP 成功当作搜索成功。

免费联网实测曾收到与 Python 无关的山东 GDP 摘要，以及和卡皮巴拉同名的商品。增加主题匹配和广告过滤后复测，隐式问题“Python 编程语言是什么？”耗时 4.550 秒，明确问题“帮我查一下卡皮巴拉是什么”耗时 3.244 秒，各得到 3 条相关来源。此处只测检索链路，没有让对话模型再生成答案。

## 离线复现

```powershell
python -m evals.run_reader_recovery --opencode-only
python -m pytest -q backend/tests/test_opencode_only_mode.py backend/tests/test_opencode_only_resilience.py backend/tests/test_opencode_only_console.py backend/tests/test_opencode_public_search.py backend/tests/test_qq_opencode_vision.py
```

回放由内存数据库、模拟 HTTP 和本地投递替身执行。12 轮中 6 轮由 GLM 接手，2 轮主模型恢复，4 轮主备同时异常。共模拟投递 11 条，余下 1 次旁听按策略静默。请求目的主机集合只有 `opencode.ai`。输出在本地 `data/reviews/reader_recovery/opencode_only.json`。故障模拟验证了路由、投递和静默策略，不代表真实角色回答质量。
