# 架构说明

这份文档回答三个问题：系统由哪些部分组成、每个部分为什么这样选、这个选择的代价是什么。
证据一栏只写能重放的东西：测试名或者评测条目。

## 1. 组件图

```mermaid
flowchart LR
    UI["demo: Streamlit"] -->|HTTP| API["api: FastAPI"]
    API --> PG[("postgres: 事实来源")]
    API --> RD[("redis: 队列 + 结果缓存")]
    W["worker: 取任务、跑仿真"] --> RD
    W --> PG
    S["scheduler: 补投与超时"] --> RD
    S --> PG
    M["migrate: alembic 一次性"] --> PG
    API --> QD[("qdrant: 版本化向量集合")]
    AG["agent: 有界工具调用"] --> PG
    AG --> RD
```

服务清单见根目录 `compose.yaml`：postgres、redis、qdrant、一次性 migrate、api、worker、scheduler、ui。
所有端口只绑 `127.0.0.1`，因为这些服务没有鉴权。

## 2. 一次仿真的时序

```mermaid
sequenceDiagram
    participant U as 调用方
    participant A as api
    participant P as postgres
    participant R as redis
    participant W as worker
    U->>A: POST /v1/experiments
    A->>P: 按 request_hash 幂等插入 job (queued)
    A->>R: 入队 job_id
    Note over A,R: 入队失败不回滚 job，只置 dispatch_pending
    A-->>U: 202 + job_id
    W->>R: 取任务
    W->>P: 条件更新 running + attempt_token
    W->>W: 跑仿真（硬超时）
    W->>P: 条件写回终态（token 必须匹配）
    W->>R: 写结果缓存
    U->>A: GET /v1/experiments/{id}
    A->>R: 先读缓存
    A->>P: 缓存缺失或损坏时回源
    A-->>U: job 视图
```

## 3. 组件决策

| 组件 | 问题 | 选择 | 代价 | 证据 |
|---|---|---|---|---|
| 仿真核心 | 旧脚本用全局变量、不可并发 | 重写成纯函数内核，旧入口保留薄包装 | 两套入口要长期保持一致 | `tests/sim/test_reorg_equivalence.py::test_reorg_is_bit_identical`、`test_only_legacy_entry_modules_at_repo_root` |
| 幂等 | 重复提交会产生重复任务 | 用规范化请求的 SHA-256 做唯一键，重复提交返回同一个 job | 参数顺序被规范化后，语义相同的请求无法区分 | `tests/jobs/test_repository.py::test_idempotency_and_version`、`test_request_key_is_stable_and_order_sensitive` |
| 队列 | 引入 Celery 会多一层 broker 语义 | 直接用 Redis 列表，自写 reserve/ack/recover | 补投、超时、去重都要自己实现 | `tests/jobs/dispatch/test_redis_queue.py::test_reserve_ack_and_recover` |
| 事实来源 | 只靠 Redis 会丢任务 | 状态只写 PostgreSQL，Redis 只做队列和缓存 | 每次查询多一次数据库往返，热路径要缓存 | `tests/jobs/test_cache.py::test_cache_deleted_or_unavailable_returns_database` |
| 终态写入 | 超时后旧 worker 仍可能写回 | 写回条件带 `attempt_token` 与 `status='running'` | 每次写回多一个条件，失败必须当数据返回 | `tests/jobs/test_repository.py::test_expire_running_rejects_late_finish`、`tests/jobs/test_worker.py::test_late_finish_rejected` |
| 调度器 | 入队可能失败、Redis 可能被清空 | 定期扫描 queued 且未投递的任务并补投 | 最坏情况延迟一个扫描周期 | `tests/jobs/test_reconcile.py::test_enqueue_failure_then_reconcile`、`test_redis_flush_requeues` |
| API | 前端要能独立替换 | 只暴露 HTTP 契约和统一错误信封 | 前端多一次网络往返 | `tests/api/test_experiments.py::test_http_contract`、`test_error_envelope_carries_request_id` |
| Agent | 模型可能乱调工具或烧预算 | 白名单加服务端预算（工具数、实验数、轮数），租约保证同会话串行 | 会话并发被牺牲；预算用尽就停 | `tests/agent/test_tools.py::test_forged_tool_name_rejected`、`test_third_submission_rejected`、`test_budget_survives_restart` |
| 数值一致 | 模型会编造带单位的数字 | 回答里带单位的数值必须能在工具结果、检索原文或用户问题里找到，否则替换成「见上表」并记 flag | 合法但三处都没有出现的数字也会被替换 | `tests/agent/test_report.py::test_numbers_must_come_from_tools`、`test_numbers_in_retrieved_text_and_question_are_supported`、`test_clause_numbers_are_not_extracted` |
| 注入防御 | 检索文本可能包含指令 | 检索结果只当数据；工具白名单与参数校验在服务端 | 无法利用文档里的"更好建议" | `tests/agent/test_workflow.py::test_injected_doc_cannot_call_unlisted_tool` |
| 检索融合 | 小语料上向量检索不稳定 | 应用层混合（BM25 + 稠密），而不是依赖向量库原生融合 | 融合权重和候选集要自己维护 | 评测报告「检索消融」：hybrid 0.889（16.00/18） |
| 检索部署 | 检索结果不能"看起来成功"但实际用了另一种模式 | 建索引在宿主 GPU，查询编码在容器 CPU；集合名带 `IndexVersion` 后缀；默认 bm25，配置了 hybrid 就必须能跑，缺模型、Qdrant 或索引时启动失败，查询时出错直接抛出 | 镜像从 697 MB 涨到 2.64 GB；Qdrant 挂了检索接口就报错；默认不开重排：容器 CPU 上 hybrid p95 0.21 s、rerank p95 4.6 s（7 个候选） | `tests/rag/test_runtime.py::test_hybrid_without_models_refuses_to_start`、`test_stale_index_refuses_to_start`、`test_partial_index_refuses_to_start`；`tests/rag/test_retrieve.py::test_dense_failure_raises` |
| 规范原文 | 仓库公开，3GPP 原文复制需书面许可 | 原文与规范块只在本地，容器只读挂载，CI 拦截被跟踪的原文 | 干净 clone 只有 7 条项目说明 | `.github/workflows/ci.yml` 的 `check_public_docs` 第二步；`tests/rag/test_corpus.py::test_missing_local_file_is_skipped` |
| 模型费用 | live 模式下调用量和花费不受控 | 每次调用先在 advisory lock 下按最坏情况预留费用，超过月度预算就拒绝；调用后按服务商返回的 usage 结算，缺 usage 时保留估算 | 估算偏保守，预算会比实际花费更早用完 | `tests/llm/test_usage.py::test_call_is_refused_before_reaching_the_model_when_budget_is_spent`、`test_concurrent_reservations_never_overshoot_the_budget` |
| 演示模式 | 现场没有 API key 也要能演示 | 脚本化 LLM，替换的只有"决策"这一步 | 回答质量不代表真实模型 | `tests/llm/test_mock.py::test_mock_mode_needs_no_llm_config`、`tests/agent/test_mock_mode.py::test_mock_answer_is_built_from_real_retrieval` |
| 演示界面 | 前端容易绕过 API 直接读库 | 只允许 HTTP 调用，源码禁止 import 后端 | 界面能展示的信息受 API 限制 | `tests/delivery/test_demo_static.py::test_demo_uses_http_only` |
| 部署 | 手动起五个服务不可复现 | 一个 compose 文件，migrate 一次性服务，健康检查串起依赖 | 需要 Docker + WSL 2 | `tests/delivery/test_smoke.py::test_smoke`（重启 api 后同一 job 仍可查） |

## 4. 已知边界

- **没有鉴权**：服务只绑 127.0.0.1，不要公网暴露。
- **规范语料只在本机**：TS 38.101-1 原文和规范块不进 Git；没有本地语料时检索只覆盖 7 条项目说明。
- **重排默认关闭**：见上表「检索部署」。
- **模型权重不进 Git**：`models/` 由 `python -m rf_copilot.rag.models download` 按固定 revision 下载并逐文件校验。
- **Agent 评测用脚本化模型**：验证的是白名单、预算、租约、状态与注入防御，不是真实模型的工具选择质量。
- **单机压测**：延迟不可迁移，只能看冷/热缓存与并发档位的相对关系。
