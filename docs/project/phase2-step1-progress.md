# 阶段二 Task 3.1 执行记录

范围：只准备本机依赖，不执行 Task 3.2—3.7 或 Task 4。

2026-11-03：检查当前项目和系统。

- 当前 checkout 有用户尚未提交的仿真代码，保留原样；按照桌面环境要求复用当前 checkout。
- 未找到 docker 命令、常见系统级或用户级 Docker Desktop 安装目录。
- wsl --status 提示未安装 WSL，尚不能运行 Linux 容器。
- 已添加 compose.yaml：PostgreSQL 16、Redis 7、loopback 端口、健康检查、PostgreSQL 数据卷、Redis 256 MB/noeviction。
- 已添加首次初始化测试库脚本与 .env.example；生成本机 .env 的随机密码，不输出密码。
- 已在 pyproject.toml 添加 backend 可选依赖组，并提供 BACKEND_SETUP.md 操作指南。
- 本步骤仅配置和文档变更，使用配置解析与运行检查验证，不添加镜像配置内容的单元测试。
- pip 初次运行无法写入沙箱临时目录，改用 outputs/backend-setup-tmp 后重新安装。
- 沙箱内网络连接失败，使用允许联网的执行方式及现有构建工具（--no-build-isolation）成功安装 backend/dev 依赖；停止了等待构建依赖下载的旧安装进程。
- pip check：No broken requirements found；九项后端依赖均可查询版本；使用 SQLAlchemy make_url 验证两个数据库 URL 的数据库名、主机、端口、用户名和密码均与配置一致，未输出凭据。
- git diff --check 通过；pyproject.toml 可解析，.env 被 Git 忽略。
- 全量 pytest -q 在收集阶段出现 3 个错误：test_engine.py、test_legacy_parity.py、test_metrics.py 均因缺少 rf_copilot.sim.schemas 无法导入。本次没有修改这些仿真文件。
- 未运行 docker compose config 或容器/连接验收，因为 Docker/WSL 尚未安装；不把静态检查当作服务可用的证明。

状态：运行验收尚未完成；必须安装 WSL/Docker 并验证两个容器 healthy、两个数据库与 Redis 的 Python 连接。

2026-11-04：Task 3 实施时复查，本机仍无 WSL/Docker。改用 E 盘便携 PostgreSQL 16.2 与 Redis 7.2.12 完成运行验收（位置和启停命令见 `BACKEND_SETUP.md` §7）；`rf_copilot`、`rf_copilot_test` 两库可连接，Redis 返回 PONG，`alembic upgrade head` 成功。容器方式的验收仍未执行，`compose.yaml` 保留。
