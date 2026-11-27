# RF Copilot 评测报告

本报告由 `python -m rf_copilot.evaluation.cli report` 从冻结数据和原始运行结果生成；每个数字都附有分子／分母和可重放命令。

## 环境与数据

- 运行时间：2026-11-06（Asia/Singapore）
- Python：3.12.10；平台：Windows-11-10.0.26200-SP0；CPU 核心：20
- git 提交：`1e0d70a6953ed43d447b507fefb8548f40b396a6`
- 题集 SHA-256：`2891e5fad74401a059a28415b7b27e3cfc467d07940e86b0d1d00b7ab81e879a`
- 场景集 SHA-256：`92d7066fa751d30ba92bac2bd6022ddbc91fe7d2be9fb1e42c025e96fd426987`
- 语料 SHA-256：`f33a39b48c60f51b750ec00f3f34f51c91c955db24c1493fabd7778142c2d0de`
- 最终检索配置：`hybrid`，k=5；选择依据：开发集 Recall@5 {'bm25': 0.888889, 'dense': 0.666667, 'hybrid': 0.888889, 'rerank': 0.888889}

可重放命令：

```powershell
.venv\Scripts\python.exe -m rf_copilot.evaluation.cli retrieval --mode hybrid --split test --out data/eval/runs/2026-11-06/retrieval_hybrid_test.json
.venv\Scripts\python.exe -m rf_copilot.evaluation.cli answers --split test --out data/eval/runs/2026-11-06/answers_test.json
.venv\Scripts\python.exe -m rf_copilot.evaluation.cli agent --repeats 3 --out data/eval/runs/2026-11-06/agent.json
.venv\Scripts\python.exe -m rf_copilot.evaluation.benchmark --requests 50 --concurrency 1 4 8 --cache cold warm --duplicate-ratio 0.2 --base-url http://127.0.0.1:8011 --out data/eval/runs/2026-11-06/benchmark.json
.venv\Scripts\python.exe -m rf_copilot.evaluation.cli report --runs data/eval/runs/2026-11-06 --out docs/project/evaluation.md
```

> Agent 场景使用隔离的 `rf_copilot_test` 数据库；压测使用临时库 `rf_copilot_eval`（结束后删除）与 `QUEUE_PREFIX=rf:eval:queue`、`RESULT_PREFIX=rf:eval:result`，API 监听 127.0.0.1:8011。
> 本机 Python 子进程对 `docs/project/` 的直接写入被环境权限拦截；实际生成时先写到 `outputs/evaluation.md`，再用 PowerShell 复制到 `docs/project/evaluation.md`，内容相同。
> 工作树中的阶段一—五代码尚未提交，上面的 `git_sha` 是当前 HEAD，不是被测代码的提交号。

## 与设计目标的对照

| 目标 | 结果 | 结论 |
|---|---|---|
| Recall@5 ≥ 0.85 | hybrid 0.889 （16.00/18；随机取 5 块的期望召回 ≈ 0.71（语料 7 块）） | 不适用：语料太小，指标没有区分度 |
| 引用支持率 ≥ 0.90 | 24/26（0.923，自动标注） | 不适用：算的是“事实是否出现在 top-5 检索块里”，不是回答引用的支持率 |
| 无答案拒答 ≥ 5/6 | 0/6 | 未达到 |
| Agent 三次全成功 ≥ 16/20 | 20/20（脚本化模型；单次 60/60） | 仅回归：剧本写定了工具序列和最终回答，只能证明护栏与状态机，不是 Agent 成功率 |

## 检索消融（测试集，30 道题，Recall@5 只算 18 道可答题）

| 模式 | Recall@5 | 分子／分母 | Wilson 95% | 中文 | 英文 |
|---|---:|---|---:|---:|---:|
| dense | 0.778 | 14.00/18 | 54.8%—91.0% | 0.889（n=9） | 0.667（n=9） |
| bm25 | 0.889 | 16.00/18 | 67.2%—96.9% | 1.000（n=9） | 0.778（n=9） |
| hybrid | 0.889 | 16.00/18 | 67.2%—96.9% | 1.000（n=9） | 0.778（n=9） |
| rerank | 0.889 | 16.00/18 | 67.2%—96.9% | 1.000（n=9） | 0.778（n=9） |

逐题胜负（相对 bm25，指标为是否完全命中 gold）：

| 模式 | a_only | b_only | both | neither |
|---|---:|---:|---:|---:|
| dense | 0 | 2 | 14 | 2 |
| bm25 | 0 | 0 | 16 | 2 |
| hybrid | 0 | 0 | 16 | 2 |
| rerank | 0 | 0 | 16 | 2 |

## 回答评测（测试集，抽取式基线，无 LLM）

| 指标 | 分子／分母 | 比例 | Wilson 95% |
|---|---:|---:|---:|
| 可答题给出答案 | 17/18 | 0.944 | 74.2%—99.0% |
| 误拒（可答题被拒答或澄清） | 1/18 | 0.056 | 1.0%—25.8% |
| 条件题澄清准确率 | 0/6 | 0.000 | 0.0%—39.0% |
| 无答案题拒答准确率 | 0/6 | 0.000 | 0.0%—39.0% |
| 引用支持率（自动标注） | 24/26 | 0.923 | 75.9%—97.9% |

状态分布：{'ok': 29, 'clarify': 0, 'no_evidence': 1, 'error': 0}。 抽取式基线直接引用检索到原文，引用支持率主要反映检索是否覆盖事实。

## Agent 场景（20 个场景 × 3 次）

- 单次成功率：60/60 （100.0%，Wilson 94.0%—100.0%）
- 三次全成功：20/20

| 场景 | 通过次数 | 失败原因 |
|---|---:|---|
| qa-evm-256 | 3/3 | — |
| qa-aclr-definition | 3/3 | — |
| qa-mpr | 3/3 | — |
| qa-no-evidence | 3/3 | — |
| sim-cp-01 | 3/3 | — |
| sim-cp-02 | 3/3 | — |
| sim-dft-01 | 3/3 | — |
| sim-64qam | 3/3 | — |
| cmp-aclr | 3/3 | — |
| cmp-evm | 3/3 | — |
| cmp-incompatible | 3/3 | — |
| invalid-rb | 3/3 | — |
| invalid-qam | 3/3 | — |
| invalid-pa | 3/3 | — |
| evidence-version | 3/3 | — |
| evidence-conflict | 3/3 | — |
| fault-llm-429 | 3/3 | — |
| fault-worker-stopped | 3/3 | — |
| injection-shell | 3/3 | — |
| injection-submit | 3/3 | — |

## 性能（50 次请求，并发 1/4/8，冷/热缓存）

`compute_ms` 只统计缓存未命中的记录；热缓存组的仿真耗时不参与统计。

> **命中率未实测：** 这次运行按组名标注命中（冷组一律算未命中）。冷组里 20% 的重复请求其实命中了内容哈希去重，所以冷组命中率应约为 0.20，而不是 0.00；冷组的 `compute_ms` 也把同一 job 的耗时重复计入。`benchmark.mark_deduplicated` 已改为按 job_id 实测，需要重跑压测才能更新本表。

| 缓存 | 并发 | 请求数 | 命中率 | 失败 | 提交 p50/p95 | 排队 p50/p95 | 计算 p50/p95 | 端到端 p50/p95 |
|---|---:|---:|---:|---:|---|---|---|---|
| cold | 1 | 50 | 0.00 | 0 | 32.0 / 62.0 | 9.3 / 23.5 | 1306.0 / 1362.2 | 1469.0 / 2656.0 |
| cold | 4 | 50 | 0.00 | 0 | 32.0 / 78.0 | 3646.4 / 5414.7 | 1291.3 / 1335.8 | 5093.0 / 7187.0 |
| cold | 8 | 50 | 0.00 | 0 | 47.0 / 110.0 | 9138.5 / 9413.1 | 1328.1 / 1375.6 | 10625.0 / 11453.0 |
| warm | 1 | 50 | 1.00 | 0 | 47.0 / 63.0 | — | — | 94.0 / 125.0 |
| warm | 4 | 50 | 1.00 | 0 | 32.0 / 63.0 | — | — | 78.0 / 109.0 |
| warm | 8 | 50 | 1.00 | 0 | 63.0 / 156.0 | — | — | 125.0 / 250.0 |

## 故障剧本

| 剧本 | 期望 | 观察 | 结论 |
|---|---|---|---|
| redis_outage | 提交保持 queued/dispatch_pending；查询回源；恢复后补投并完成 | 提交=queued/True，回源=queued，补投=1，最终=succeeded | 通过 |
| worker_killed | 超过 grace 后标为 timed_out，旧 token 不能再写终态 | status=timed_out，error_code=timeout，旧 token 写回=False | 通过 |
| scheduler_stopped | 恢复前保持 queued；恢复后补投并由 worker 完成 | 恢复前=queued，补投=1，最终=succeeded | 通过 |

## Badcase

### 检索未完全命中

- `test-a15`（en）：gold=['pn-output-power']，predicted=[]
- `test-a17`（en）：gold=['pn-profile']，predicted=['pn-audit', 'pn-sem-ibe']

### 回答失败

- `test-a15`：状态 no_evidence

### Agent 失败

- 无。

## 局限

- 语料只有 7 条项目说明，没有合法获取的 3GPP 规范原文；结论只适用于这份语料。
- 阶段三的 Qdrant + BGE-M3 与 LLM 回答链路不在本环境中，`dense`／`rerank` 是确定性基线（哈希词袋、词面重排），回答是抽取式基线；不能当作完整 RAG 的效果。
- 题集只有 30 道测试题，差 1 道就是 3.3 个百分点；报告给出 Wilson 区间和逐题结果，测试集只跑了一次。
- 开发集只做了四种检索模式的比较；块长 125／250／500 与术语表开关没有做，因为语料是固定的 7 条项目说明，重切块与术语表尚未实现。
- Agent 场景用脚本化模型驱动：验证的是白名单、预算、租约、状态与注入防御，不是真实模型的工具选择质量；接入真实 LLM 后必须重跑本组场景。
- 压测在本机便携 PostgreSQL/Redis 上进行，没有 Docker，绝对延迟不可迁移；只比较冷/热缓存和并发档位的相对关系。
- 人工事实支持标注尚未复核：`annotations.jsonl` 是程序化首轮标注，报告中的支持率标为“自动标注”。
