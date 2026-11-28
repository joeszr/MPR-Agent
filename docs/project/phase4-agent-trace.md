# 阶段四 Agent 端到端演示记录

日期：2026-11-06（Asia/Singapore）。演示库为临时数据库 `rf_copilot_agentdemo`，演示结束后已删除，未写入开发库或测试库。

## 方法与边界

- 模型用 `ScriptedLLM` 按脚本返回：当前环境没有 `LLM_BASE_URL`／`LLM_API_KEY`／`LLM_MODEL`，无法执行真实 LLM 的 live 冒烟；脚本化模型只替代「决策」这一步，其余环节都是真实组件。
- 真实组件：阶段二的 `ExperimentService` 与仓储、阶段一的 `simulate`、本地 PostgreSQL、`ToolRunner` 的白名单／参数校验／事务内预算预留、`PostgresSaver` 检查点。
- 三个请求分别使用新的数据库连接与新的 `AgentService`，模拟进程重启；会话状态与预算都来自 PostgreSQL。
- 报告表格由 `render_comparison` 生成；解释文字经过 `check_numbers` 校验。

## 场景

同一会话依次完成：查 ACLR 口径 → 提交 (0,1) → 等待 → 提交 (120,12) → 等待 → 对比 → 报告；最后再提交第 3 个实验，验证实验预算拒绝。

## 请求与状态

| # | 问题 | 状态 | job_ids | 轨迹条数 |
|---|---|---|---|---|
| 1 | 对比 RB (0,1) 和 (120,12) 在 256QAM 下哪个先被 ACLR 限制。先查 ACLR 口径，再跑 (0,1)。 | waiting | 8e8ee1d2 | 2 |
| 2 | (0,1) 已跑完。请提交 (120,12)。 | waiting | 7f763ad6 | 1 |
| 3 | 两个实验都完成了，对比一下哪个先被 ACLR 限制。 | answered | — | 1 |
| 4 | 再提交一个 seed=7 的实验。 | answered | — | 1 |

请求 1、2 返回 `waiting`；仿真由演示脚本同步执行（生产环境由 worker 异步执行）。请求 3 返回 `answered`，报告见下节。

## 真实仿真结果

| job | rb_start | 状态 | 输出功率 dB_ref | ACLR 左 值/裕量 dB | ACLR 右 值/裕量 dB | EVM 值/裕量 % |
|---|---:|---|---:|---|---|---|
| 8e8ee1d2 | 0 | pass | 27.31 | 85.33 / 54.33 | 314.76 / 283.76 | 3.245 / 0.255 |
| 7f763ad6 | 120 | pass | 26.15 | 76.34 / 45.34 | 76.47 / 45.47 | 3.414 / 0.086 |

两个配置都通过；ACLR 裕量 (0,1) 为 54.33 dB、(120,12) 为 45.34 dB，但 EVM 裕量只有 0.26% 与 0.09%，实际更紧的约束是 EVM。

## 完整工具轨迹

| # | 工具 | 状态 | 耗时 ms | request_key 前缀 | 结果摘要 |
|---|---|---|---:|---|---|
| 1 | search_knowledge | ok | 32 | b79b5f23 | 检索 5 条，状态 ok |
| 2 | submit_simulation | ok | 44 | b79b5f23 | job 8e8ee1d2，状态 queued |
| 3 | submit_simulation | ok | 29 | bd694a9c | job 7f763ad6，状态 queued |
| 4 | compare_experiments | ok | 28 | 6758ac56 | 一致=True，差值 5 项 |
| 5 | submit_simulation | error | 0 | c9def6c7 | experiment_budget_exhausted |

第 5 条是第 4 个请求的预算拒绝：`experiment_budget_exhausted`。拒绝也会写入轨迹，但不消耗工具预算。最终计数：工具 4/6，实验 2/2，派发器收到 2 个 job。

## 报告（请求 3，节选）

```markdown
## 结论
两个实验都通过，参数档一致。ACLR 裕量分别为 54.33 dB 与 45.34 dB，因此 (120,12) 更接近 ACLR 限制；EVM 裕量只有 0.26% 与 0.09%，实际上更紧的约束是 EVM。

## 实验对比
| 项目 | 实验 A | 实验 B | 差值（A−B） |
|---|---|---|---|
| job_id | `8e8ee1d2-fade-4b8e-9823-0105124d7d44` | `7f763ad6-6ad0-4ebc-91fe-65879493ea68` | — |
| 参数 rb_count | 1 | 12 | — |
| 参数 rb_start | 0 | 120 | — |
| 输出功率（dB_ref） | 27.31 | 26.15 | 1.16 |
| ACLR（左）（dB） | 85.33 | 76.34 | 8.99 |
| ACLR（左） 裕量（dB） | 54.33 | 45.34 | 8.99 |
| ACLR（右）（dB） | 314.76 | 76.47 | 238.28 |
| ACLR（右） 裕量（dB） | 283.76 | 45.47 | 238.28 |
| EVM（%） | 3.24 | 3.41 | -0.17 |
| EVM 裕量（%） | 0.26 | 0.09 | 0.17 |
| IBE（判定） | not_evaluated | not_evaluated | — |
| SEM（判定） | pass | pass | — |

## 规范依据
- [pn-cp-thresholds] project-sim-thresholds 2.2（project-v1）：CP 波形的判定阈值（legacy_cp_v1）：ACLR 限值 31 dB；EVM 限值按调制阶数取值，QPSK 17.5%、16QAM 12.5%、64QAM 8%、256QAM 3.5%。
- [pn-aclr] project-numerical-audit 3.1（project-v1）：ACLR（邻道泄漏比）是主信道功率与相邻信道功率之比，单位为 dB；本项目分别记录 aclr_left 与 aclr_right，数值越大表示泄漏越小、裕量越大。
- [pn-output-power] project-numerical-audit 3.2（project-v1）：输出功率以 dB_ref 为单位记录；MPR 是参考功率与实测输出功率的差值。参考功率不可用的参数组合（例如部分 HZW_HB、256QAM 分配）不计算 MPR。
- [pn-dft-thresholds] project-sim-thresholds 2.3（project-v1）：DFT 波形的判定阈值（legacy_dft_v1）：QPSK EVM 限值 3.5%。DFT 只在 12×RB 数不含 2、3、5 以外素因子时才有有效网格，否则实验状态为 skipped。
- [pn-audit] project-numerical-audit 3.3（project-v1）：数值审计记录：HZW_HB 功放在 256QAM、较大 RB 分配下可能找不到有限输出功率，实验以 error 结束；同一配置重复提交会命中内容哈希，返回同一个 job_id。
```

上面 `pn-output-power` 和 `pn-audit` 两条是当时的语料原文，**2026-11-27 已更正**，原文是错的，见 `data-card.md` 第 1 节。

引用来自请求 1 的检索结果，当时跨请求保存在 LangGraph 检查点中。**2026-11-26 更正：** 这会让后续问题带上旧引用，并把本应是 no_evidence 的回答报成 answered，现已改为每个请求只引用本请求自己的检索结果；重放这条轨迹时，请求 3 需要重新检索才会有引用。说明文字里的 54.33 dB、45.34 dB、0.26%、0.09% 都能在工具结果中找到，未被替换。

## 预算拒绝（请求 4）

第 3 个实验被拒绝，Agent 返回：预算已用尽，未提交新实验。

## 限制

- 未执行真实 LLM 的 live 演示；`OpenAICompatibleClient` 已实现超时与一次重试，配置三个 `LLM_*` 变量后即可用 `POST /v1/questions` 跑同一场景。
- 检索使用本地关键词实现（BM25 风格的确定性检索）与项目说明语料；阶段三的 Qdrant + BGE-M3 混合检索替换同一 `Retriever.search` 接口。
- 当前语料只有 `project_note`，没有合法获取的规范原文，因此引用只代表项目说明，不代表标准符合性。
