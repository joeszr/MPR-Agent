# 数据卡

## 1. 语料

| 项目 | 值 |
|---|---|
| 文件 | `data/knowledge/chunks.jsonl` |
| 块数 | 7 |
| 来源文档 | 2 篇项目说明：`project-sim-thresholds`（判定阈值）、`project-numerical-audit`（数值口径） |
| 类型 | 全部 `project_note` |
| SHA-256 | `c2899d66f517c92473ae83a31a7a5e4ef540dbfd7be19f21d2f64eec72907553`（2026-11-27 更正后；更正前为 `f33a39b4…`） |

**2026-11-27 更正两条事实错误。** 两处都是代码修复之后语料没有跟着改，真实模型接入后照原文引用，才被发现：
- `pn-audit`：原文说"HZW_HB 在 256QAM、较大 RB 分配下可能找不到有限输出功率"。这是 DFT 搜索误用 MP1 起点（-25 dB）造成的假象，修复后 DFT (120,12) 在 3.8 dB 通过。现改为说明起点、`no_valid_point` 的真实含义和这次修复。
- `pn-output-power`：原文说"部分 HZW_HB、256QAM 分配"没有参考功率。实际上当前参数档对所有配置都没有标定参考功率，MPR 一律不计算。

受影响的测试题 `test-a06`、`test-a16` 的 `required_facts` 同步改成新事实（题面不变）。场景 `cmp-incompatible` 原来靠提交 `engine-v2` 制造口径不一致，`engine_version` 限定为 `engine-v1` 后改为对比 CP 与 DFT（阈值档不同）。三份数据已重新冻结，评测在 `data/eval/runs/2026-11-27/` 重跑；2026-11-06 的运行结果原样保留。

**没有 3GPP 规范原文。** 项目名里的「RF」指的是射频仿真，不是规范文本库；这 7 条说明是
按 3GPP 的术语口径自写的项目内约定，引用时必须写明 `project-v1`，不能当成标准原文。

因此：本项目的检索与回答结论只适用于这份语料；语料外的技术问题，系统应当回答"没有证据"。

### 1.1 本地规范语料（不进 Git）

规范原文（TS 38.101-1、TR 21.905）的版权归 3GPP 组织伙伴所有，复制或再分发需要书面许可
（[3GPP Terms of Use](https://www.3gpp.org/terms-of-use)）。本仓库是公开的，所以：

| 内容 | 位置 | 是否提交 |
|---|---|---|
| 原始 docx | `data/raw/` | 否（`.gitignore`、`.dockerignore`） |
| 来源清单：文件名、版本、发布、sha256、来源页、下载日期 | `data/raw/manifest.jsonl` | 是，只有元数据 |
| 校对后的规范块 | `data/knowledge/local/standard_chunks.jsonl` | 否；容器运行时只读挂载 |

CI 的 `check_public_docs` 在 `data/raw/`（清单除外）或 `data/knowledge/local/` 下发现被跟踪的文件就失败。
语料由 `rf_copilot.rag.corpus.load_corpus` 合并两份文件，本地文件不存在时跳过；
**干净 clone 只有上面 7 条项目说明**，`/v1/meta` 的 `retrieval.standard_chunks` 为 0。
`verify_manifest` 校验本地原文与清单的哈希一致，原文被替换会报错。

## 2. 题集

| 项目 | 值 |
|---|---|
| 文件 | `data/eval/questions.jsonl` |
| 题数 | 60（dev 30 / test 30） |
| 语言 | 每种划分各 15 中 / 15 英 |
| 类别 | answerable 36 / conditional 12 / no_answer 12 |
| SHA-256 | `0feed998f5afa27db977ee7d9a8ceb000e57d29ab3d89ba1405b43074861ab21`（2026-11-27 重新冻结） |

**划分用途**：dev 只用来选检索配置（`data/eval/retrieval_config.json`），test 只跑一次并写进
评测报告。改测试集会改变哈希，`rf_copilot.evaluation.cli report` 会拒绝生成报告。

**类别定义**：

- `answerable`：答案能由 gold 块直接支持，评测算 Recall@5 与引用支持率；
- `conditional`：需要先澄清条件才有答案，评测澄清准确率；
- `no_answer`：语料里没有答案，正确行为是拒答，评测拒答准确率。

无答案题需要显式标 `behavior`，与类别不一致会被数据校验拒绝
（`tests/evaluation/test_dataset.py::test_behavior_must_match_category`）。

## 3. 场景集

| 项目 | 值 |
|---|---|
| 文件 | `data/eval/scenarios.jsonl` |
| 条目 | 20 个 Agent 场景（问答、提交、对比、非法参数、证据冲突、故障注入、提示注入） |
| SHA-256 | `a09368c8357f76c479014598b0f3bfc3f5fcb6c35df2364d53b8ae81a68e458c`（2026-11-27 重新冻结） |

场景用隔离数据库运行，不写开发库；每个场景重复 3 次，报告里给出单次与三次全通过两个分母。

## 4. 标注

- `data/eval/runs/2026-11-06/annotations.jsonl` 是**程序化首轮标注**，判据见
  `docs/project/annotation-guide.md`：只判断引用原文是否支持事实，不评价文风。
- 报告里的「引用支持率 24/26（0.923）」标注为"自动标注"，人工复核尚未完成。
  复核后应同步更新评测报告，以及对外材料里引用这个比例的地方。

## 5. 隐私与许可

- 语料与题集都是项目自写内容，不含第三方规范原文、不含个人信息。
- 运行结果目录 `data/eval/runs/` 记录机器名之外的平台信息（Python 版本、CPU 核数），不含用户名与路径。
- 演示脚本 `data/demo/mock_script.yaml` 是手写的固定回答，不含任何真实模型输出。
