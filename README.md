# DeepDiligence

**智能投研尽调与对话平台** · [快速启动](#快速启动) · [生成第一份报告](#生成第一份报告) · [检索评测](#检索评测) · [代码导航](#代码导航)

DeepDiligence 把行业报告、研究文献、公开网页和业务数据放进同一个研究流程。你可以先问一个具体问题，核对原文和页码，再生成带参考来源的行业投研报告，下载 Markdown 和 PDF，并在同一对话里继续追问。

> 例如，研究数字人电商直播时，先查白皮书如何定义市场规模，再核对不同年份的统计口径，最后要求报告列出哪些增长判断仍缺少证据。

| 使用场景 | 在平台里怎么做 | 得到什么 |
| --- | --- | --- |
| 查证一个数字 | 在「知识库」中上传文档，使用「测试混合检索」 | 命中的片段、来源文件和可用的页码或章节 |
| 对比多份材料 | 在「研搜对话」中指定知识库、附件或公开资料 | 可以继续追问的分析结果和工具调用记录 |
| 交付行业报告 | 选择「行业投研报告」，写明行业、地区、时间和资料范围 | 对话内的 Markdown 正文，以及按任务归档的 `.md` 和 `.pdf` 文件 |

## 系统架构

```mermaid
flowchart TD
    UI["React · TypeScript"] -->|"提交问题和任务模式"| API["FastAPI"]
    API --> Agent["DeepAgents / LangGraph 主智能体"]
    Agent -->|"按需调用"| Gate["联网熔断器 · Redis + Lua"]
    Gate -->|"放行或探测"| Web["公开网络 · Tavily"]
    Agent -->|"按需调用"| SQL["业务数据 · MySQL"]
    Agent -->|"按需调用"| KB["私有知识库 · 混合检索"]
    Agent --> File["读取会话附件"]
    KB --> Dense["Milvus 向量检索"]
    KB --> Sparse["PostgreSQL 关键词检索"]
    Agent -->|"汇总证据"| Result["对话回答 / 行业投研报告"]
    Result -->|"报告模式"| Export["Markdown + PDF"]
    Agent --> Events["运行事件与调用明细"]
    Events --> DB["PostgreSQL 持久化"]
    Events -->|"WebSocket 实时更新"| UI
```

主智能体根据研究问题选择信息源。网络、业务数据库和私有知识库分别由三个子智能体负责，会话附件由主智能体直接读取。PostgreSQL 通过 SQLAlchemy 保存账号、对话、运行事件和知识库数据。MySQL 提供独立的业务查询示例。

### 私有文档如何参与回答

1. **解析与分块**。知识库支持 PDF、DOCX、Markdown 和 TXT。解析器保留可提取的页码与标题路径。系统按页或章节组织父块，目标约 720 个 Token，再切出目标约 180 个 Token、重叠约 36 个 Token 的子块。扫描件与复杂图表可选用 [MinerU](#可选的-mineru-文档解析)。
2. **并行召回**。本地嵌入服务用 `intfloat/multilingual-e5-small` 生成 384 维向量。Milvus 按语义检索子块，PostgreSQL 同时按 BM25 检索关键词，便于匹配公司简称、指标名和年份。
3. **融合与溯源**。加权倒数排名融合（RRF）根据关键词覆盖度和查询中的标识符调整两路权重。系统按父块去重，把命中的子块扩展为父块上下文，同时保留子块对应的来源位置。

### 联网检索异常时如何继续调研

网络搜索助手调用 Tavily 前先向 Redis 申请放行。多个后端进程使用同一 Redis 地址和熔断键时，共享一个熔断器。[Lua 脚本](app/tools/search_breaker.lua) 在 Redis 内原子判断状态、分配探测资格和记录调用结果。Redis 只保存状态、连续失败次数、截止时间和标识符，不保存查询词、密钥或搜索结果。

| 状态 | 默认行为 |
| --- | --- |
| Closed（关闭） | 正常调用 Tavily。成功会清零连续失败次数，连续失败 3 次后进入 Open。空结果属于成功，无效请求不计入服务故障。 |
| Open（打开） | 30 秒内跳过外部 HTTP 请求，直接返回降级信息。 |
| Half-open（半开） | 冷却结束后的第一个请求获得探测资格，其他请求直接降级。探测成功恢复 Closed，失败重新进入 Open。若探测进程退出，租约到期后允许下一次探测。 |

搜索超时、限流或熔断时，工具返回 `status=degraded`、原因和熔断状态。提示词要求助手停止本轮联网重试，改用用户允许的已有证据，明确标注无法核实的结论。若 Redis 不可用，为避免多个实例同时绕过熔断器，系统暂时跳过联网检索。若已取得搜索结果但写入状态失败，仍将结果交给助手。可在「调用明细」中查看降级原因。

### 如何复盘一次调研

前端通过 `POST /api/conversations/{conversation_id}/runs` 提交问题。后端返回 `run_id` 后，前端通过 `/ws/conversations/{conversation_id}` 接收进度。一次任务的报告和运行事件都关联到同一个 `run_id`，便于在多轮对话里找到对应的文件和执行记录。

在对话中展开「深度研搜过程 → 调用明细」，可以查看模型请求与响应摘要、重试、工具输入与返回值、耗时，以及模型服务返回的 Token 用量。系统对记录限长并遮蔽部分敏感字段。长对话会向模型提供历史摘要和近期消息，原始消息仍保存在数据库中。

## 快速启动

准备 Python 3.12、[uv](https://docs.astral.sh/uv/)、Node.js 22.12 或更高版本、pnpm 10 和 Docker Compose。以下命令从仓库根目录执行，适用于本地开发。

### 1. 获取项目并配置模型

```bash
git clone https://github.com/bzscl/deeps.git
cd deeps
```

首次启动时，将 [`.env.example`](.env.example) 复制为根目录下的 `.env`。PowerShell 可用 `Copy-Item .env.example .env`，macOS 或 Linux 可用 `cp .env.example .env`。已有配置时请保留原文件。

| 配置项 | 用途 |
| --- | --- |
| `OPENAI_BASE_URL`、`OPENAI_API_KEY`、`LLM_MODEL` | 填入支持工具调用的 OpenAI 兼容模型配置，模板以 DeepSeek 为例 |
| `TAVILY_API_KEY` | 联网检索密钥。未填写或使用模板占位值时，联网工具直接降级 |
| `REDIS_URL`、`REDIS_PORT` | 默认连接 `redis://127.0.0.1:56379/0`。修改 Compose 的宿主机端口时请同步更新连接地址 |
| `TAVILY_BREAKER_KEY` | 默认 `deepdiligence:breaker:tavily`。共享额度的实例使用相同键，不同环境或独立额度使用不同键 |
| `TAVILY_FAILURE_THRESHOLD`、`TAVILY_COOLDOWN_SECONDS`、`TAVILY_TIMEOUT_SECONDS` | 默认连续失败 3 次熔断，冷却 30 秒。Tavily 连接和读取超时各为 8 秒，探测租约为两倍超时加 2 秒 |
| `APP_DATABASE_URL`、`POSTGRES_*`、`MYSQL_*` | 使用下方 Compose 服务时可沿用模板中的本地开发配置 |
| `EMBEDDING_BASE_URL`、`MILVUS_URI` | 模板分别连接本机的 `8180` 和 `19530` 端口。当前私有知识库无需部署 RAGFlow |

> 文档解析和向量化可在本机完成。使用外部模型时，相关文档片段、问题和工具结果可能随请求发送给模型服务。请先确认资料允许外发，勿提交真实密钥。

### 2. 启动数据库和检索服务

```bash
docker compose --env-file .env -f docker/docker-compose.yaml up -d
docker compose -f docker/milvus/docker-compose.yaml up -d
docker compose -f docker/embedding/docker-compose.yaml up -d
```

已有部署可以单独运行 `docker compose --env-file .env -f docker/docker-compose.yaml up -d --wait redis`，随后同步 Python 依赖并重启后端。

按模板配置，PostgreSQL 使用端口 `55432`，MySQL 使用 `3307`。首次启动时，嵌入服务需要下载模型。请等数据库就绪后再启动后端，等 [Milvus 健康检查](http://127.0.0.1:9091/healthz) 和 [嵌入服务健康检查](http://127.0.0.1:8180/health) 通过后再上传文档。

### 3. 启动后端

```bash
uv sync --locked --inexact
uv pip install "pymilvus==2.5.18"
uv run --no-sync uvicorn app.api.server:app --host 127.0.0.1 --port 8000 --reload
```

当前锁文件尚未包含 `pymilvus`，因此单独安装，并用 `--no-sync` 启动以保留这个依赖。访问 [API 健康检查](http://localhost:8000/api/health)，看到 `{"status":"ok"}` 即表示后端已启动。接口参数见 [FastAPI 文档](http://localhost:8000/docs)。

### 4. 启动前端

另开一个终端，在仓库根目录执行以下命令。

```bash
cd frontend
pnpm install --frozen-lockfile
pnpm dev
```

打开 [http://localhost:5173](http://localhost:5173)，注册并登录。前端默认连接 `http://localhost:8000`，自定义地址可参考 [前端环境变量模板](frontend/.env.example)。

## 可选的 MinerU 文档解析

在「知识库 → 上传并构建检索索引」选择 **MinerU**，再上传 PDF、DOCX 或点击已有文档的「重建检索索引」。已完成的文档会显示 MinerU 标记。解析方式只影响本次操作，现有索引不会自动重建。Markdown、TXT 和对话附件沿用原有处理方式。

MinerU 在后端本机的独立 Python 环境中执行。首次使用前在项目根目录安装一次，以下为 Windows PowerShell 命令。

```powershell
uv venv --python 3.12 runtime/mineru
uv pip install --python runtime/mineru/Scripts/python.exe "mineru==4.4.6"
```

Linux 和 macOS 将第二条命令中的解释器路径换成 `runtime/mineru/bin/python`。已有独立环境可在 `.env` 设置 `MINERU_PYTHON` 指向其 Python 解释器。默认 PDF 档位为 `MINERU_PDF_TIER=flash`，需要更复杂的版面识别时可选 `basic`、`standard` 或 `advanced`。DOCX 使用 Flash。首次 OCR 或切换档位可能需联网下载模型，单次解析超时默认 600 秒，可通过 `MINERU_TIMEOUT_SECONDS` 调整。修改配置后重启后端。

解析器将表格行列转为 Markdown，提取图注、图表文字、脚注和可识别的公式，并保留 PDF 页码和章节。检索范围取决于 MinerU 实际返回的文字，无文字的图片不会仅凭文件路径入库。解析失败会在文档状态中提示，可切换解析方式重试。详见 [MinerU 本地 SDK](https://opendatalab.github.io/MinerU/usage/sdk_api/)。

## 生成第一份报告

1. 在「知识库」新建一个名为「电商行业」的库，上传仓库自带的 [《2026 数字人电商直播白皮书》](docs/knowledge_base/电商行业/2026数字人电商直播白皮书.pdf)。
2. 等文档状态变为「可检索」，在「测试混合检索」中输入“报告如何定义数字人电商直播？” 查看命中的原文与页码，展开「查看父块上下文」核对上下文。
3. 回到对话，选择「行业投研报告」，提交下面的研究任务。

```text
请仅使用「电商行业」知识库中的白皮书，生成中国数字人电商直播行业投研报告。
重点分析市场规模、产业链、竞争格局和增长驱动因素。
请区分历史数据与预测值，为每项关键数字标注年份、单位和原文页码。
资料不足的地方列入待核实事项，不要自行补齐。
```

报告模板依次包含**执行摘要、行业规模与增长、产业链与竞争格局、增长驱动与行业趋势、风险与待核实事项、参考来源**。任务完成后，从「输出文件」下载 `行业投研报告.md` 和 `行业投研报告.pdf`。

切回「研搜对话」继续追问，例如“刚才哪些结论依赖预测值？请逐条列出依据和对应页码。” 关键结论应对照原始材料复核。

## 检索评测

[100 道展示题](eval/results/retrieval_demo_100.csv) 包含金融 20 题、电商 13 题和文献 67 题。每题标注一个证据组，前 K 条结果中命中目标文档的任一参考页即计入召回。

| 证据召回率 | 按长度分块 + 向量检索 | 父子分块 + 混合检索 | 变化 |
| --- | ---: | ---: | ---: |
| Top‑1 | 46% | 54% | +8 个百分点 |
| Top‑3 | 59% | 66% | +7 个百分点 |
| Top‑5 | 65% | 70% | +5 个百分点 |
| Top‑8 | 73% | 81% | +8 个百分点 |

[查看评测口径与复核方法](eval/README.md) · [查看检索对比脚本](eval/compare_hybrid_retrieval.py)

## 代码导航

| 想了解的问题 | 代码入口 |
| --- | --- |
| 前端如何提交问题，后端如何启动任务？ | [前端请求](frontend/src/lib/api.ts) → [FastAPI 的 `start_run`](app/api/server.py) → [主智能体](app/agent/main_agent.py) |
| 如何调整报告结构或导出方式？ | [报告提示词](app/prompt/prompts.yml) · [双格式归档](app/agent/reports.py) · [PDF 排版](app/utils/word_converter.py) |
| 文档如何入库并被检索？ | [入库流程](app/knowledge/ingestion.py) · [父子分块](app/knowledge/chunker.py) · [混合检索](app/knowledge/retriever.py) · [加权 RRF](app/knowledge/lexical.py) |
| 如何追踪模型重试与工具调用？ | [模型请求](app/agent/model_trace.py) · [工具事件](app/agent/trace.py) · [实时推送](app/api/monitor.py) |

### 运行后端测试

在仓库根目录运行 [测试套件](tests/)，覆盖报告导出、知识库入库与检索、调用追踪和会话权限等功能。

```bash
uv run --no-sync python -m unittest discover -s tests
```

默认跳过需要真实 Redis 的集成测试。先启动本地 Redis，在 PowerShell 中设置 `$env:TEST_REDIS_URL = "redis://127.0.0.1:56379/0"` 后再运行上面的命令。测试使用独立随机键并在结束时清理，Tavily 和模型请求均使用模拟响应。

Windows 下若上传测试提示找不到 `.upload-*.partial` 文件，请检查临时目录路径是否过长。可在当前 PowerShell 中用 `New-Item -ItemType Directory -Force .\tmp` 创建短路径，再运行 `$env:TMPDIR = (Resolve-Path .\tmp).Path` 后重试。
