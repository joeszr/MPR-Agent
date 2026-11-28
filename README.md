# RF Copilot

射频仿真的诊断助手：把「查规范」「跑仿真」「对比结果」连成一条可重放、可解释的链路。
没有 API key 也能完整演示：默认的 mock 模式用脚本替掉模型决策这一步，工具调用、引用校验和
数值一致性检查都是真的。

[![CI](https://github.com/joeszr/MPR-Agent/actions/workflows/ci.yml/badge.svg)](https://github.com/joeszr/MPR-Agent/actions/workflows/ci.yml)

![演示：问答页返回带引用的回答](docs/project/img/demo-answer.png)

上图是 mock 模式的问答页：顶部标注「演示模式」，回答里的数字交给引用原文，
下面每条「规范依据」都能展开看原文。截图取自本机实际运行的界面。

## 为什么做

射频仿真脚本通常是一个大文件加一堆全局变量：跑得出结果，但说不清依据，也无法复现和对比。
这个项目把三件事拆开做：

1. **仿真**：纯函数内核，输入输出有 schema，同一份请求得到同一份结果；
2. **任务**：提交后是带状态的 job，谁在跑、跑到哪、失败原因都能查；
3. **回答**：结论必须带引用，带单位的数字必须来自工具结果，查不到证据就说查不到。

和 GenOnet 这类「让模型生成仿真代码」的路线不同：这里不让模型写代码，只让它在
4 个白名单工具之间做选择，代码和预算都由服务端约束。

## 架构

```mermaid
flowchart LR
    UI["Streamlit 演示界面"] -->|HTTP| API["FastAPI"]
    API --> PG[("PostgreSQL 事实来源")]
    API --> RD[("Redis 队列/缓存")]
    W["worker"] --> RD
    W --> PG
    S["scheduler"] --> RD
    AG["有界 Agent"] --> PG
```

| 组件 | 职责 | 关键取舍 |
|---|---|---|
| `rf_copilot/sim` | 纯函数仿真内核，schema 校验，固定种子可重放 | 旧脚本保留薄包装，用等价性测试锁定 |
| `rf_copilot/jobs` | 任务状态、幂等提交、Redis 队列、超时回收、结果缓存 | 状态只写 PostgreSQL，Redis 可丢 |
| `rf_copilot/api` | HTTP 契约与统一错误信封 | 前端只能走 HTTP，不能 import 后端 |
| `rf_copilot/agent` | 有界工具调用：白名单、会话预算、租约、数值检查 | 模型只能选工具，不能越过预算 |
| `rf_copilot/rag` | 检索、引用、模型权重下载与哈希校验 | 应用层混合检索，不依赖向量库原生融合 |
| `rf_copilot/evaluation` | 冻结题集、消融、压测、故障剧本 | 报告由代码生成，数字带分母 |
| `demo/app.py` | 三个页面：问答、实验、对比 | 只调 HTTP，证明 API 是完整的 |

设计取舍与证据见 [docs/project/architecture.md](docs/project/architecture.md)。

## 快速开始

前置条件：

- Windows：Docker Desktop（WSL 2 后端）+ 虚拟化已启用；Linux：Docker Engine 加 Compose 插件。
- 没有 Docker 也能跑，见下面的「本机开发」。
- 演示模式不需要任何 API key。

### 首次搭建

```bash
cp .env.example .env          # 把 POSTGRES_PASSWORD 换成只含字母和数字的本机密码
docker compose up -d --build
# 打开 http://127.0.0.1:8501
```

- 所有端口只绑 `127.0.0.1`，**不要暴露到公网**：服务没有鉴权。
- `migrate` 是一次性服务，`api`/`worker`/`scheduler` 等它成功后启动。
- 首次拉镜像和构建需要联网，模型权重要另外下载（见「模型」）。

### 已有环境复用

已按 `BACKEND_SETUP.md` 在本机跑便携 PostgreSQL／Redis 时，不要重装、不要迁移，
直接复用现有库，只起 Python 侧的进程：

```powershell
# 1) 启动本机 PostgreSQL 与 Redis（路径见 BACKEND_SETUP.md 第 7 节）
.\.local\pgserver\pgserver\pginstall\bin\pg_ctl.exe -D .\.local\pgdata -l .\.local\pg.log -o "-p 5432 -c listen_addresses=127.0.0.1" start
.\.local\redis\redis-server.exe .\.local\redis\redis.conf --port 6379 --bind 127.0.0.1 --dir .\.local\redis-data --maxmemory 256mb --maxmemory-policy noeviction

# 2) 建表并起 API、worker、调度器（后三条各开一个终端）
.\.venv\Scripts\python.exe -m alembic upgrade head
.\.venv\Scripts\python.exe -m uvicorn rf_copilot.api.app:build --factory --host 127.0.0.1 --port 8000
.\.venv\Scripts\python.exe -m rf_copilot.jobs.worker
.\.venv\Scripts\python.exe -m rf_copilot.jobs.reconcile --interval 15

# 3) 起演示界面
.\.venv\Scripts\python.exe -m pip install -e ".[demo]"
$env:RF_API_URL = "http://127.0.0.1:8000"
.\.venv\Scripts\python.exe -m streamlit run demo/app.py
```

存储位置：数据库文件在 `.local/pgdata`，Redis 数据在 `.local/redis-data`，模型权重在
`models/`，都在 E 盘本项目下；Compose 部署用 `POSTGRES_DATA_DIR` / `QDRANT_DATA_DIR`
两个变量把数据卷固定在同一个盘上。这些目录都不进 Git。

### 模型与检索索引

检索默认是 **bm25**，不需要模型和索引，干净 clone 直接可用。`RETRIEVAL_MODE=hybrid`
（BM25 + BGE-M3 稠密，RRF 融合）要求模型、Qdrant 和当前版本的完整索引都在；缺任何一样
API 启动就报错退出，查询时 Qdrant 出错也直接报错，不会悄悄退回 BM25。

启用稠密检索（在 `.env` 里设 `RETRIEVAL_MODE=hybrid`）：

```bash
# 1) 下载固定 revision 的 BGE-M3 与重排模型到 models/（约 4.6 GB，逐文件校验哈希）
python -m rf_copilot.rag.models download --target models
# 2) 宿主机装 GPU 依赖后建索引（集合名由语料哈希、模型 revision、块长决定）
pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cu126
pip install -e ".[rag]"
python -m rf_copilot.rag.ingest --device cuda --chunk-tokens 250
# 3) 重启 api；容器在 CPU 上编码查询
docker compose up -d --wait
```

语料或模型变了就要重新跑第 2 步：旧集合不会被读，API 启动时报 `IndexUnavailable` 并给出要跑的命令。
`RETRIEVAL_MODE=rerank` 打开交叉编码器重排，但容器 CPU 上 p95 约 4.6 秒，默认不开。
规范原文和规范块只在本地，见 [data-card](docs/project/data-card.md) 第 1.1 节。

下载时按文件逐一校验 SHA-256，哈希不对就丢弃并报错，不会静默使用半个文件。

### 切换 live 模式

```bash
RF_LLM_MODE=live
LLM_BASE_URL=https://api.example.com/v1
LLM_API_KEY=...
LLM_MODEL=...
LLM_UNIT_PRICE_PER_1M=2.5      # 每 1M 输入 token 的价格
LLM_MONTHLY_BUDGET=20          # 本月（UTC）花费上限，与价格同一币种
# 可选：LLM_OUTPUT_PRICE_PER_1M（输出单价，不填则同输入）、
#       LLM_TEMPERATURE=0、LLM_MAX_TOKENS=1024、LLM_TIMEOUT_S=60、
#       LLM_EXTRA_BODY（服务商专有字段，JSON）
```

接 DeepSeek 时必须加 `LLM_EXTRA_BODY={"thinking": {"type": "disabled"}}`：它默认开启思考模式，
而带 tools 的请求在思考模式下要求把每轮返回的 `reasoning_content` 原样传回，否则返回 400；
本项目不回传这个字段。`.env.example` 末尾有一份完整的 DeepSeek 配置示例。

五项必填缺任何一项，**启动就失败**并指出缺的是哪一项，不会等到第一次请求才 401。

每次调用都记入 `llm_usage` 表（token、费用、会话）。调用前先按最坏情况（提示词每个字符算 1 个
输入 token，加上 `LLM_MAX_TOKENS` 个输出 token）预留费用；本月已花费加上这次的最坏情况超过
`LLM_MONTHLY_BUDGET` 就直接拒绝，不会发请求，Agent 返回 `budget_exhausted`。预留在 PostgreSQL
advisory lock 下进行，并发请求也不会一起冲破上限。`GET /v1/meta` 返回本月已花费 `month_cost`。
这是本项目侧的硬上限；服务商控制台的消费上限仍建议一起设置。

## 演示路线

对应 5 分钟视频的四段：

1. **问答带引用**：问「256QAM 的 EVM 要求是什么？」，看「规范依据」里的条款和原文；
   再问一个语料外的问题，看它拒答而不编造。
2. **提交仿真**：实验页填参数提交，界面每 2 秒轮询，状态从 queued 走到 succeeded。
3. **对比报告**：对比页选两个 job，参数差异、指标与裕量并排显示，差值口径写在下方。
4. **故障处理**：停掉 Redis 后提交仍然成功（状态落在 PostgreSQL，恢复后补投并完成）。

mock 模式演示时，界面顶部会常驻「演示模式：回答由脚本生成」，讲解时主动说明这一点。

## 评测摘要

完整报告（含分母、Wilson 区间、逐题结果、可重放命令）见
[docs/project/evaluation.md](docs/project/evaluation.md)。

| 指标 | 结果 |
|---|---|
| 检索 Recall@5（hybrid，测试集） | 0.889（16.00/18） |
| 引用支持率（自动标注，未人工复核） | 24/26（0.923） |
| Agent 单次成功率 | 60/60 |
| Agent 三次全成功 | 20/20 |
| 无答案题拒答准确率 | 0/6（**未达标**） |
| 热缓存端到端 p50（并发 8） | 125 ms |

无答案拒答是明确的失败项：抽取式基线不会主动拒答。这条留在报告里而不是删掉，
因为它是下一步最该修的地方。

## 设计取舍

- **Redis 队列 vs Celery**：只用 Redis 列表 + 自写 reserve/ack/recover，少一层 broker；
  代价是补投、超时和去重都要自己实现。Celery 只在 `DISPATCHER` 配置里预留，未实现。
- **应用层混合检索 vs 向量库原生融合**：小语料上 BM25 已经不弱，融合权重放在应用层更容易消融；
  代价是候选集和权重自己要维护。
- **PostgreSQL 是事实来源**：Redis 只做队列和缓存，清空 Redis 不会丢任务；代价是查询多一次往返，
  靠结果缓存压住热路径。
- **Agent 有界**：工具数、实验数、轮数都有服务端预算，同会话用租约串行；代价是并发被牺牲。
- **mock 模式**：只替换「模型决策」，其余链路真实；代价是回答质量不代表真实模型。

## 局限与下一步

- **不符合 3GPP 认证**：语料是 7 条自写项目说明，没有规范原文，结论只适用于这份语料。
- **重排默认关闭**：交叉编码器在容器 CPU 上太慢（p95 约 4.6 秒），默认用 hybrid。
- **单用户、没有鉴权**：只能在本机跑。
- **题集只有 30 道测试题**：差一道就是 3.3 个百分点，报告给出区间而不给单一分数。
- **Agent 评测用脚本化模型**：验证的是白名单、预算、租约与注入防御，不是真实模型的工具选择质量。
- 下一步：补无答案拒答、人工复核引用支持率、接入真实模型后重跑 20 个场景。

## 许可证与数据来源

- 代码：仓库里还没有 LICENSE 文件，公开发布前需要作者选定许可证（缺少许可证时默认保留所有权利）。
- 数据：`data/knowledge/chunks.jsonl` 与 `data/eval/*.jsonl` 都是项目自写内容，
  不含第三方规范原文，不含个人信息；字段与划分说明见 [docs/project/data-card.md](docs/project/data-card.md)。
- 计算：引用支持率来自程序化首轮标注，人工复核未完成，报告里已标注。
