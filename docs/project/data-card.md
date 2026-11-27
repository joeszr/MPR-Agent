# 数据卡

## 1. 语料

| 项目 | 值 |
|---|---|
| 文件 | `data/knowledge/chunks.jsonl` |
| 块数 | 7 |
| 来源文档 | 2 篇项目说明：`project-sim-thresholds`（判定阈值）、`project-numerical-audit`（数值口径） |
| 类型 | 全部 `project_note` |
| SHA-256 | `f33a39b48c60f51b750ec00f3f34f51c91c955db24c1493fabd7778142c2d0de` |

**没有 3GPP 规范原文。** 项目名里的「RF」指的是射频仿真，不是规范文本库；这 7 条说明是
按 3GPP 的术语口径自写的项目内约定，引用时必须写明 `project-v1`，不能当成标准原文。

因此：本项目的检索与回答结论只适用于这份语料；语料外的技术问题，系统应当回答"没有证据"。

## 2. 题集

| 项目 | 值 |
|---|---|
| 文件 | `data/eval/questions.jsonl` |
| 题数 | 60（dev 30 / test 30） |
| 语言 | 每种划分各 15 中 / 15 英 |
| 类别 | answerable 36 / conditional 12 / no_answer 12 |
| SHA-256 | `2891e5fad74401a059a28415b7b27e3cfc467d07940e86b0d1d00b7ab81e879a` |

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
| SHA-256 | `92d7066fa751d30ba92bac2bd6022ddbc91fe7d2be9fb1e42c025e96fd426987` |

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
