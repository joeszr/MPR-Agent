# Task 3.1：Windows 本地依赖准备

本步骤准备 PostgreSQL、Redis、连接配置和独立测试库；HTTP 接口、jobs 表和 worker 由后续步骤实现。

## 1. 安装 WSL 2 和 Docker Desktop

在 Windows 的任务管理器 → 性能 → CPU 查看“虚拟化”是否已启用。若未启用，需要到 BIOS/UEFI 启用对应选项。

按用户偏好，将 Ubuntu 的发行版数据安装到 `E:\WSL\Ubuntu`。WSL 的 Windows 系统组件仍会使用系统盘；发行版数据与 Docker 数据的位置分别配置。

以管理员身份打开 PowerShell，先只安装 WSL 基础组件，不自动安装 Ubuntu：

```powershell
wsl --install --no-distribution
```

按提示重启电脑，再打开 PowerShell，更新 WSL 并指定 Ubuntu 的安装目录：

```powershell
wsl --update
wsl --version
wsl --set-default-version 2
New-Item -ItemType Directory -Force -Path E:\WSL | Out-Null
wsl --install -d Ubuntu --location E:\WSL\Ubuntu
```

按提示设置 Ubuntu 用户名和密码，然后在 PowerShell 中检查：

```powershell
wsl --list --verbose
```

Ubuntu 对应的 VERSION 应为 2。`E:\WSL\Ubuntu` 使用新的目标目录，不要放入已有项目。若提示不支持 `--location`，先确认 WSL 更新完成，再查看 `wsl --help`；不要退回不带位置参数的 Ubuntu 安装命令。

官方位置参数说明：https://learn.microsoft.com/en-us/windows/wsl/basic-commands#install 。若已经安装过 Ubuntu，应先检查现状，再选择迁移方式，不要注销发行版。

从 https://docs.docker.com/desktop/setup/install/windows-install/ 下载适合电脑架构的 Docker Desktop。安装后启动它，使用 WSL 2 后端和 Linux containers，等待引擎运行，再重新打开 PowerShell。

```powershell
docker version
docker compose version
```

`docker version` 应同时显示 Client 和 Server。仅显示 Client 或提示无法连接 daemon 时，先检查 Docker Desktop 是否正在运行。

官方说明：https://learn.microsoft.com/en-us/windows/wsl/install 。WSL 安装可能启用系统功能并要求重启。

## 2. 进入项目并准备 Python 依赖

```powershell
Set-Location E:\PyProject\MPR_python
```

项目使用 `.venv`。若目录尚不存在，先执行 `python -m venv .venv`。无需激活虚拟环境，直接使用其中的解释器：

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[backend,dev,agent]"
.\.venv\Scripts\python.exe -m pip check
```

`backend` 可选依赖组准备了 FastAPI、Pydantic 2、SQLAlchemy 2.0、psycopg、Alembic、redis-py、Uvicorn 和 HTTPX；`agent` 组固定 LangGraph 1.2.20 与 langgraph-checkpoint-postgres 3.2.0，供 `POST /v1/questions` 使用。版本范围写在 pyproject.toml 中，目前不是完整依赖锁文件；容器构建使用 requirements-backend.lock，该锁文件已包含 agent 组。

## 3. 准备本机环境变量

若 `.env` 已经存在，保留它；只有不存在时才复制：

```powershell
if (-not (Test-Path -LiteralPath .env)) {
    Copy-Item -LiteralPath .env.example -Destination .env
}
notepad .env
```

将其中三处 `replace_with_local_password` 替换为相同的本机密码，推荐仅用字母和数字，避免 URL 编码问题。若本步骤已生成随机密码，则无需再次替换。不要把 `.env` 发到聊天或提交 Git。

变量的含义：

| 变量 | 用途 |
|---|---|
| POSTGRES_USER / POSTGRES_PASSWORD | Compose 初始化数据库账户 |
| DATABASE_URL | Python/SQLAlchemy 连接开发库 rf_copilot |
| TEST_DATABASE_URL | 测试连接独立数据库 rf_copilot_test |
| REDIS_URL | Python 连接本机 Redis |

Compose 会自动读取根目录 `.env`。这些变量不会自动成为 PowerShell 的环境变量；后续 Python 配置层通过 pydantic-settings 读取 `.env`。

这里的 localhost URL 用于 Windows 上运行的 Python；未来 worker 放进容器后，数据库与 Redis 主机名分别改成 `postgres` 和 `redis`。

## 4. 启动 PostgreSQL 与 Redis

```powershell
docker compose config --quiet
docker compose up -d --wait postgres redis
docker compose ps
```

首次启动需要联网拉取镜像。预期两个服务均为 `healthy`。端口仅发布到 `127.0.0.1`：PostgreSQL 为 5432，Redis 为 6379。

PostgreSQL 数据保存在命名卷 postgres_data 中。首次初始化会创建开发库，并执行 docker/postgres/init/001-test-database.sql 创建测试库；本步骤尚不创建 jobs 表。

Redis 内存上限为 256 MB，策略为 noeviction：内存不足时写入报错，不自动淘汰队列消息。

## 5. 验证数据库、Redis 和 Python 连接

使用默认账户 rf_copilot 分别连接，输出应各自对应数据库名称（若修改了 POSTGRES_USER，同步替换下面的用户名）：

```powershell
docker compose exec postgres psql -U rf_copilot -d rf_copilot -c "SELECT current_database();"
docker compose exec postgres psql -U rf_copilot -d rf_copilot_test -c "SELECT current_database();"
docker compose exec redis redis-cli ping
docker compose exec redis redis-cli CONFIG GET maxmemory maxmemory-policy
```

Redis 应返回 PONG；配置应包含 268435456 字节和 noeviction。

从 Windows Python 验证带密码的数据库连接与 Redis 连接（不打印连接密码）：

```powershell
@'
from dotenv import dotenv_values
from sqlalchemy import create_engine, text
from redis import Redis

config = dotenv_values('.env')
for key, expected in [('DATABASE_URL', 'rf_copilot'), ('TEST_DATABASE_URL', 'rf_copilot_test')]:
    engine = create_engine(config[key])
    with engine.connect() as connection:
        actual = connection.execute(text('SELECT current_database()')).scalar_one()
        assert actual == expected, (key, actual)
        print(f'{key}: connected to {actual}')
    engine.dispose()
client = Redis.from_url(config['REDIS_URL'], socket_connect_timeout=3, socket_timeout=3)
assert client.ping()
print('REDIS_URL: PONG')
client.close()
'@ | .\.venv\Scripts\python.exe -
```

这一步通过，才能确认容器健康、Windows 端口和 Python 驱动整条链路均可用。

## 6. 日常启停与排查

```powershell
docker compose stop
docker compose up -d --wait postgres redis
docker compose logs --tail 50 postgres redis
```

`stop` 不删除 PostgreSQL 数据。不要为了排错随意删除数据卷。修改 `.env` 中的密码不会修改已有数据卷中的数据库密码。

如果复用了已有 PostgreSQL 卷，初始化目录不会再次自动执行。可以单独补建测试库，脚本不会清空任何数据库：

```powershell
docker compose exec postgres psql -v ON_ERROR_STOP=1 -U rf_copilot -d postgres -f /docker-entrypoint-initdb.d/001-test-database.sql
```

遇到端口占用时先检查本机已有服务，再决定修改端口；若修改 compose.yaml 的主机端口，也必须同步修改 .env 中对应 URL。

完成标准：两个容器 healthy，两个数据库可连接，Redis 返回 PONG，Python 连接检查全部通过。

## 7. 无 Docker／WSL 时的本机回退（2026-11-04 已完成）

本机尚未安装 WSL 与 Docker，Task 3 的验证改用 E 盘上的便携组件；`compose.yaml` 保留，安装 Docker 后仍可按第 4 节启动。

| 组件 | 位置 | 版本 | 说明 |
|---|---|---|---|
| PostgreSQL | `.local/pgserver/pgserver/pginstall` | 16.2 | 来自 PyPI `pgserver` 轮子，数据目录 `.local/pgdata` |
| Redis | `.local/redis` | 7.2.12 | 社区 Windows MSYS2 构建，下载后按官方 SHA-256 校验；数据目录 `.local/redis-data` |
| Python | `.venv` | 3.12.10 | 复用既有环境 |

两个数据库已创建：`rf_copilot`、`rf_copilot_test`；账户和密码沿用 `.env`。`.local/` 已在 `.gitignore` 中，不进入 Git。

```powershell
# 启动 PostgreSQL
.\.local\pgserver\pgserver\pginstall\bin\pg_ctl.exe -D .\.local\pgdata -l .\.local\pg.log -o "-p 5432 -c listen_addresses=127.0.0.1" start

# 启动 Redis（另开终端，或放到后台；前台运行时不要关闭窗口）
.\.local\redis\redis-server.exe .\.local\redis\redis.conf --port 6379 --bind 127.0.0.1 --dir .\.local\redis-data --maxmemory 256mb --maxmemory-policy noeviction

# 建表 / 升级
.\.venv\Scripts\python.exe -m alembic upgrade head

# 停止
.\.local\pgserver\pgserver\pginstall\bin\pg_ctl.exe -D .\.local\pgdata stop
.\.local\redis\redis-cli.exe -p 6379 shutdown nosave
```

Redis 仍只作为队列和缓存，任务状态以 PostgreSQL 为准；Redis 数据丢失不影响 `jobs` 表。`BACKEND_SETUP.md` 第 4 节的 Docker 路径仍是后续部署方式。

## 8. Task 4：运行后台仿真（2026-11-05）

先按第 7 节启动现有 E 盘 PostgreSQL 和 Redis，在项目根目录分别打开三个 PowerShell 终端：

```powershell
# 终端 1：API
.\.venv\Scripts\python.exe -m uvicorn rf_copilot.api.app:build --factory --host 127.0.0.1 --port 8000

# 终端 2：单任务 worker（Ctrl+C 退出）
.\.venv\Scripts\python.exe -m rf_copilot.jobs.worker

# 终端 3：补偿扫描，每 15 秒执行一次
.\.venv\Scripts\python.exe -m rf_copilot.jobs.reconcile --interval 15
```

提交并查询一个真实 CP 仿真，示例使用 PowerShell 内置 HTTP 命令，不生成临时 JSON 文件：

```powershell
$payload = @{
    configs = @(@{
        waveform = 'cp'; profile_id = 'fr1_100m_30k_legacy_v1'
        rb_start = 0; rb_count = 1; mod_order = 256; pa_model = 'HZW_HB'
        seed = 42; trials = 1; threshold_profile_id = 'legacy_cp_v1'
        engine_version = 'engine-v1'
    })
} | ConvertTo-Json -Depth 5
$job = Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/v1/experiments -ContentType application/json -Body $payload
$job
Invoke-RestMethod -Uri "http://127.0.0.1:8000/v1/experiments/$($job.job_id)" | ConvertTo-Json -Depth 12
```

新任务会经历 queued → running → succeeded/failed/timed_out。重复提交返回已有任务编号；稍后再次查询可看到 result 中的试验指标。作业 succeeded 表示计算执行结束，是否满足指标由 SimResult 的 status/metrics 表示，不等同于规范认证。

worker 将最多两个配置放入同一个 spawn 子进程，共用 120 秒硬时限。scheduler 对超过 150 秒的 running 任务标记超时；已失败或超时的任务不会自动重跑。Redis 队列丢失时，仍处于 queued 的数据库任务将补投。

缓存 TTL 为 24 小时，只缓存成功作业。查询先读取数据库状态元数据，缓存命中时不加载数据库的大结果字段；缓存缺失、损坏、配置不匹配或连接失败时再读取数据库结果。QUEUE_PREFIX 和 RESULT_PREFIX 可覆盖默认 rf:queue、rf:result，测试始终使用唯一 rf-test 前缀并自动清理。

可重复运行的验证：

```powershell
.\.venv\Scripts\python.exe -m pytest -q
# 只查看真实 API/worker/scheduler 的端到端结果输出
.\.venv\Scripts\python.exe -m pytest tests/jobs/test_runtime.py -q -s
```

完整测试包含一个真实 120 秒超时用例。集成测试只清理 rf_copilot_test 数据库和本次唯一 Redis 前缀，不运行 FLUSHALL；临时进程输出文件位于 E 盘项目目录并在测试结束后自动删除。

Docker 可用时可以使用 `docker compose up -d --build`，共享镜像启动 API、worker 和 scheduler。首次本机数据库目录默认为 E 盘项目下 `.local/docker-pgdata`，也可通过 POSTGRES_DATA_DIR 指定新的 E 盘目录；不要使用已启动便携实例的数据目录。同时运行便携服务和 Compose 会发生 5432/6379 端口冲突，应选择一种运行方式。Docker 数据位置沿用前述约定。

容器依赖锁定于 requirements-backend.lock，基于当前 Python 3.12 环境生成；本机没有 Docker，容器构建与运行需要在 Docker 可用时另行验证。

## 9. 阶段四：有界 Agent（2026-11-06）

先执行 `alembic upgrade head`（新增迁移 `003_sessions`，创建 `agent_sessions` 与 `tool_invocations`）。Agent 默认关闭：在 `.env` 中配置 `LLM_BASE_URL`、`LLM_API_KEY`、`LLM_MODEL` 后重启 API，`build()` 会创建 `PostgresSaver` 检查点表并挂载 `POST /v1/questions`。

```powershell
$body = @{ question = 'ACLR 的限值是多少？先查规范，再跑 (0,1)。' } | ConvertTo-Json
$answer = Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/v1/questions `
    -ContentType application/json -Body $body
$answer
$body = @{ session_id = $answer.session_id; question = '结果出来了吗？' } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/v1/questions `
    -ContentType application/json -Body $body
```

同一 `session_id` 继续同一会话；`waiting` 表示实验已提交，稍后再问会查询而不是重新提交。同一会话的并发请求返回 409，未配置 LLM 时返回 503。每会话最多 6 次工具调用、2 个实验、7 轮决策；计数保存在 PostgreSQL，重启不清零。默认测试使用 `ScriptedLLM`，不调用付费 API；脚本化端到端演示与已知限制见 `docs/project/phase4-agent-trace.md`。
