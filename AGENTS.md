# Banso PSA

Banso PSA（Programmatic Search Agent）通过编写和执行 Python 代码完成搜索与分析。模型可以在同一会话中连续执行多个任务，复用对话历史和工具状态。项目提供两种预设：

- **Search as Code**：模型通过 `exec(code)` 在 Monty 沙箱中执行 Python，搜索网页、下载文件、解析 Excel 和 PDF。变量和内存文件在会话内保留。
- **Browser**：模型通过 Playwright MCP 操作 Chrome。每个会话使用独立的浏览器配置，页面和登录状态可跨轮保留。

`search-agent` 和 `browser-agent` 执行单次任务。`agent-chat` 默认开启搜索对话，`agent-chat browser` 开启浏览器对话。安装、配置和 Python 调用示例见 [README](README.md)。

## 模块边界

- `src/banso_psa/core/` 负责执行循环、上下文、工具和事件记录。保持核心独立于 CLI、统计展示和评测格式。
- `src/banso_psa/app/presets.py` 组装 Agent 并管理工具生命周期。搜索和浏览器的可选依赖按需导入。
- `src/banso_psa/app/cli/` 负责单次命令与多轮交互。`evaluation/batch.py` 直接使用 presets，每题新建会话。两者共用 `banso_psa.app.stats.run_stats`。

## 会话与事件

- 同一段对话复用同一对 Agent 和 TraceSession。每次 `await agent.run(task, session)` 自行记录用户输入，分配独立的 `run_id` 和步数预算。
- `session.history` 是会话历史的唯一来源。事件顺序为 `UserMessage → RunStarted → StepRecord … → RunFinished`。步数和用量按需从事件派生。
- `StepRecord` 保存模型原始回复，`RunFinished.final_answer` 保存交付给用户的答案。构建上下文时只回放用户消息和有效步骤，跳过致命错误及工具调用与结果不匹配的步骤。
- `on_step` 与历史共享已提交的记录。将嵌套的工具参数和元数据视为只读。读取事件不会恢复浏览器或 Python 运行时状态。

## 验证与评测

- 项目使用 Python 3.12+ 和 uv。`uv run pytest` 运行核心测试，`uv run --all-extras pytest` 覆盖可选工具。`tests/fakes.py` 提供模拟模型和工具。
- DeepSearchQA 评测分为批量答题、Judge 和 Score 三个阶段。本仓库负责答题，`banso-dsh` 负责裁判和计分。答题和 Judge 会产生 API 费用。复现步骤见 [DeepSearchQA](evaluation/deepsearchqa.md)。
- Batch 的 `--resume` 跳过已写入结果的题目，包括失败项。中断且尚未写入结果的题目会从头执行。比较评测时注明题集、模型、步数上限和重试方式。
- `.env`、`runs/` 和 `.playwright-mcp/` 可能含有密钥、用户输入或工具输出，不提交到仓库。工具与事件格式见 [Tools and traces](docs/tools-and-traces.md)。
