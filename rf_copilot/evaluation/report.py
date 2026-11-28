"""Build ``docs/project/evaluation.md`` from the frozen runs."""

import json
import os
import platform
import sys
from pathlib import Path

from .metrics import paired_outcomes, wilson_interval

ROOT = Path(__file__).resolve().parents[2]
FROZEN_WARNING = '测试集已变更，结论无效'


def build_report(runs: Path, out: Path, questions_path: Path,
                 scenarios_path: Path) -> int:
    frozen_path = runs.parents[1] / 'FROZEN.json'
    if not _hashes_match(frozen_path, questions_path, scenarios_path):
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(FROZEN_WARNING + '\n', encoding='utf-8')
        print(FROZEN_WARNING)
        return 1
    frozen = json.loads(frozen_path.read_text(encoding='utf-8'))
    retrieval = {item['mode']: item for item in
                 (_load(runs / f'retrieval_{mode}_test.json')
                  for mode in ('dense', 'bm25', 'hybrid', 'rerank')) if item}
    answers = _load(runs / 'answers_test.json')
    agent = _load(runs / 'agent.json')
    benchmark, benchmark_from = _load_latest(runs, 'benchmark.json')
    drills, drills_from = _load_latest(runs, 'drills.json')
    borrowed = {name: source for name, source in
                (('benchmark.json', benchmark_from), ('drills.json', drills_from))
                if source is not None and source != runs.name}
    config = _load(questions_path.parent / 'retrieval_config.json') or {}
    lines = _header(frozen, retrieval, answers, agent, config, runs.name, borrowed)
    corpus = ROOT / 'data' / 'knowledge' / 'chunks.jsonl'
    corpus_size = (sum(1 for line in corpus.read_text(encoding='utf-8').splitlines()
                       if line.strip() and not line.startswith('#')) if corpus.exists() else None)
    lines += _target_section(retrieval, answers, agent, corpus_size, int(config.get('k', 5)))
    lines += _retrieval_section(retrieval)
    lines += _answer_section(answers)
    lines += _agent_section(agent)
    lines += _benchmark_section(benchmark)
    lines += _drill_section(drills)
    lines += _badcase_section(retrieval, answers, agent)
    lines += _limitations(retrieval, answers, agent, benchmark)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text('\n'.join(lines).rstrip() + '\n', encoding='utf-8')
    print(f'wrote {out}')
    return 0


def _header(frozen: dict, retrieval: dict, answers: dict, agent: dict,
            config: dict, run: str = '2026-11-06',
            borrowed: dict[str, str] | None = None) -> list[str]:
    sample = next(iter(retrieval.values()), None) or answers or agent or {}
    return [
        '# RF Copilot 评测报告',
        '',
        '本报告由 `python -m rf_copilot.evaluation.cli report` 从冻结数据和原始运行结果生成；'
        '每个数字都附有分子／分母和可重放命令。',
        '',
        '## 环境与数据',
        '',
        f'- 运行时间：{run}（Asia/Singapore）',
        f"- Python：{sys.version.split()[0]}；平台：{platform.platform()}；"
        f"CPU 核心：{os.cpu_count()}",
        f"- git 提交：`{sample.get('git_sha', 'unknown')}`",
        f"- 题集 SHA-256：`{frozen.get('questions_sha256', '')}`",
        f"- 场景集 SHA-256：`{frozen.get('scenarios_sha256', '')}`",
        f"- 语料 SHA-256：`{frozen.get('corpus_sha256', '')}`",
        f"- 最终检索配置：`{config.get('mode', 'hybrid')}`，k={config.get('k', 5)}；"
        f"选择依据：开发集 Recall@5 {config.get('dev_recall_at_5', {})}",
        '',
        '可重放命令：',
        '',
        '```powershell',
        '.venv\\Scripts\\python.exe -m rf_copilot.evaluation.cli retrieval '
        f'--mode hybrid --split test --out data/eval/runs/{run}/retrieval_hybrid_test.json',
        '.venv\\Scripts\\python.exe -m rf_copilot.evaluation.cli answers '
        f'--split test --out data/eval/runs/{run}/answers_test.json',
        '.venv\\Scripts\\python.exe -m rf_copilot.evaluation.cli agent '
        f'--repeats 3 --out data/eval/runs/{run}/agent.json',
        '.venv\\Scripts\\python.exe -m rf_copilot.evaluation.benchmark '
        '--requests 50 --concurrency 1 4 8 --cache cold warm --duplicate-ratio 0.2 '
        '--base-url http://127.0.0.1:8011 '
        f'--out data/eval/runs/{run}/benchmark.json',
        '.venv\\Scripts\\python.exe -m rf_copilot.evaluation.cli report '
        f'--runs data/eval/runs/{run} --out docs/project/evaluation.md',
        '```',
        '',
        '> Agent 场景使用隔离的 `rf_copilot_test` 数据库；压测使用临时库 `rf_copilot_eval`（结束后删除）'
        '与 `QUEUE_PREFIX=rf:eval:queue`、`RESULT_PREFIX=rf:eval:result`，API 监听 127.0.0.1:8011。',
        '> 本机 Python 子进程对 `docs/project/` 的直接写入被环境权限拦截；实际生成时先写到'
        ' `outputs/evaluation.md`，再用 PowerShell 复制到 `docs/project/evaluation.md`，内容相同。',
        '> `git_sha` 是运行时的 HEAD；运行时工作树若有未提交改动，被测代码以随后的提交为准。',
        *([f'> {name} 不依赖语料和题集，沿用 `data/eval/runs/{source}/` 的结果，本次未重跑。'
           for name, source in sorted((borrowed or {}).items())]),
        '',
    ]


def _target_section(retrieval: dict, answers: dict | None, agent: dict | None,
                    corpus_size: int | None = None, k: int = 5) -> list[str]:
    """Compare with the design targets, saying only what the data supports.

    Three of the four targets cannot be judged from these runs: Recall@k on a corpus barely
    larger than k is near the random baseline, the support rate is computed over retrieved
    chunks rather than the answer's citations, and the agent scenarios replay a script.
    """
    hybrid = retrieval.get('hybrid') or {}
    support = (answers or {}).get('summary', {}).get('support', {})
    refusal = (answers or {}).get('summary', {}).get('refusal', {})
    single = (agent or {}).get('single_success', {})
    all_three = (agent or {}).get('all_three', {})
    recall = hybrid.get('recall', 0)
    if corpus_size:
        random_recall = min(1.0, k / corpus_size)
        baseline = f'；随机取 {k} 块的期望召回 ≈ {random_recall:.2f}（语料 {corpus_size} 块）'
        recall_verdict = ('不适用：语料太小，指标没有区分度' if random_recall >= 0.5
                          else ('达到' if recall >= 0.85 else '未达到'))
    else:
        baseline, recall_verdict = '', '达到' if recall >= 0.85 else '未达到'
    lines = [
        '## 与设计目标的对照',
        '',
        '| 目标 | 结果 | 结论 |',
        '|---|---|---|',
        f"| Recall@5 ≥ 0.85 | hybrid {recall:.3f} "
        f"（{hybrid.get('numerator', 0):.2f}/{hybrid.get('denominator', 0)}{baseline}） | "
        f"{recall_verdict} |",
        f"| 引用支持率 ≥ 0.90 | {support.get('supported', 0)}/{support.get('facts', 0)}"
        f"（{(support.get('rate') or 0):.3f}，自动标注） | "
        "不适用：算的是“事实是否出现在 top-5 检索块里”，不是回答引用的支持率 |",
        f"| 无答案拒答 ≥ 5/6 | {refusal.get('numerator', 0)}/{refusal.get('denominator', 0)} | "
        f"{'达到' if refusal.get('numerator', 0) >= 5 else '未达到'} |",
        f"| Agent 三次全成功 ≥ 16/20 | {all_three.get('numerator', 0)}/"
        f"{all_three.get('denominator', 0)}（脚本化模型；单次 "
        f"{single.get('numerator', 0)}/{single.get('denominator', 0)}） | "
        "仅回归：剧本写定了工具序列和最终回答，只能证明护栏与状态机，不是 Agent 成功率 |",
        '',
    ]
    return lines


def _retrieval_section(retrieval: dict) -> list[str]:
    if not retrieval:
        return ['## 检索消融', '', '未运行。', '']
    lines = [
        '## 检索消融（测试集，30 道题，Recall@5 只算 18 道可答题）',
        '',
        '| 模式 | Recall@5 | 分子／分母 | Wilson 95% | 中文 | 英文 |',
        '|---|---:|---|---:|---:|---:|',
    ]
    for mode in ('dense', 'bm25', 'hybrid', 'rerank'):
        data = retrieval.get(mode)
        if not data:
            lines.append(f'| {mode} | 未运行 | — | — | — | — |')
            continue
        low, high = data['wilson']
        languages = data.get('per_language', {})
        lines.append(
            f"| {mode} | {data['recall']:.3f} | {data['numerator']:.2f}/"
            f"{data['denominator']} | {low:.1%}—{high:.1%} | "
            f"{_lang(languages, 'zh')} | {_lang(languages, 'en')} |")
    lines += ['', '逐题胜负（相对 bm25，指标为是否完全命中 gold）：', '']
    lines += _paired_table(retrieval)
    lines.append('')
    return lines


def _paired_table(retrieval: dict) -> list[str]:
    baseline = retrieval.get('bm25') or next(iter(retrieval.values()))
    baseline_success = {item['id']: item['recall'] >= 1.0
                        for item in baseline['per_question']}
    lines = ['| 模式 | a_only | b_only | both | neither |', '|---|---:|---:|---:|---:|']
    for mode, data in retrieval.items():
        success = {item['id']: item['recall'] >= 1.0 for item in data['per_question']}
        ids = sorted(success)
        pair = paired_outcomes([success[item] for item in ids],
                               [baseline_success[item] for item in ids])
        lines.append(f"| {mode} | {pair['a_only']} | {pair['b_only']} | "
                     f"{pair['both']} | {pair['neither']} |")
    return lines


def _answer_section(answers: dict | None) -> list[str]:
    if not answers:
        return ['## 回答评测', '', '未运行。', '']
    summary = answers['summary']
    support = summary['support']
    lines = [
        '## 回答评测（测试集，抽取式基线，无 LLM）',
        '',
        '| 指标 | 分子／分母 | 比例 | Wilson 95% |',
        '|---|---:|---:|---:|',
        _row('可答题给出答案', summary['answers']),
        _row('误拒（可答题被拒答或澄清）', summary['false_refusal']),
        _row('条件题澄清准确率', summary['clarify']),
        _row('无答案题拒答准确率', summary['refusal']),
    ]
    if support['facts']:
        low, high = wilson_interval(support['supported'], support['facts'])
        lines.append(f"| 引用支持率（自动标注） | {support['supported']}/{support['facts']} | "
                     f"{support['rate']:.3f} | {low:.1%}—{high:.1%} |")
    else:
        lines.append('| 引用支持率（自动标注） | 0/0 | 无事实，记为 None | — |')
    lines += ['', f"状态分布：{summary['statuses']}。"
              ' 抽取式基线直接引用检索到原文，引用支持率主要反映检索是否覆盖事实。', '']
    return lines


def _agent_section(agent: dict | None) -> list[str]:
    if not agent:
        return ['## Agent 场景（20 个场景 × 3 次）', '', '未运行。', '']
    single = agent['single_success']
    all_three = agent['all_three']
    low, high = wilson_interval(single['numerator'], single['denominator'])
    rate = (single['numerator'] / single['denominator']
            if single['denominator'] else 0.0)
    lines = [
        '## Agent 场景（20 个场景 × 3 次）',
        '',
        f"- 单次成功率：{single['numerator']}/{single['denominator']} "
        f"（{rate:.1%}，Wilson {low:.1%}—{high:.1%}）",
        f"- 三次全成功：{all_three['numerator']}/{all_three['denominator']}",
        '',
        '| 场景 | 通过次数 | 失败原因 |',
        '|---|---:|---|',
    ]
    for scenario, data in agent['per_scenario'].items():
        reasons = '；'.join(data['reasons']) if data['reasons'] else '—'
        lines.append(f"| {scenario} | {data['passed']}/{data['runs']} | {reasons} |")
    lines.append('')
    return lines


def _benchmark_section(benchmark: dict | None) -> list[str]:
    if not benchmark:
        return ['## 性能（50 次请求，并发 1/4/8，冷/热缓存）', '', '未运行。', '']
    lines = [
        '## 性能（50 次请求，并发 1/4/8，冷/热缓存）',
        '',
        '`compute_ms` 只统计缓存未命中的记录；热缓存组的仿真耗时不参与统计。',
        '',
    ]
    if any('hit_basis' not in group['summary'] for group in benchmark['groups']):
        lines += [
            '> **命中率未实测：** 这次运行按组名标注命中（冷组一律算未命中）。冷组里 20% 的重复'
            '请求其实命中了内容哈希去重，所以冷组命中率应约为 0.20，而不是 0.00；'
            '冷组的 `compute_ms` 也把同一 job 的耗时重复计入。'
            '`benchmark.mark_deduplicated` 已改为按 job_id 实测，需要重跑压测才能更新本表。',
            '',
        ]
    lines += [
        '| 缓存 | 并发 | 请求数 | 命中率 | 失败 | 提交 p50/p95 | 排队 p50/p95 | '
        '计算 p50/p95 | 端到端 p50/p95 |',
        '|---|---:|---:|---:|---:|---|---|---|---|',
    ]
    for group in benchmark['groups']:
        summary = group['summary']
        lines.append(
            f"| {group['cache']} | {group['concurrency']} | {summary['n']} | "
            f"{_rate(summary['hit_rate'])} | {summary['failures']} | "
            f"{_ms(summary['submit_ms'])} | {_ms(summary['queue_ms'])} | "
            f"{_ms(summary['compute_ms'])} | {_ms(summary['e2e_ms'])} |")
    lines.append('')
    return lines


def _drill_section(drills: dict | None) -> list[str]:
    if not drills:
        return ['## 故障剧本', '', '未运行。', '']
    lines = ['## 故障剧本', '', '| 剧本 | 期望 | 观察 | 结论 |', '|---|---|---|---|']
    for drill in drills.get('drills', []):
        lines.append(f"| {drill['name']} | {drill['expected']} | {drill['observed']} | "
                     f"{'通过' if drill['passed'] else '未通过'} |")
    lines.append('')
    return lines


def _badcase_section(retrieval: dict, answers: dict | None,
                     agent: dict | None) -> list[str]:
    lines = ['## Badcase', '', '### 检索未完全命中', '']
    final_mode = 'hybrid'
    data = retrieval.get(final_mode) or next(iter(retrieval.values()), None)
    if data:
        misses = [item for item in data['per_question'] if item['recall'] < 1.0]
        lines += [f"- `{item['id']}`（{item['lang']}）：gold={item['gold']}，"
                  f"predicted={item['predicted']}" for item in misses] or ['- 无。']
    else:
        lines.append('- 未运行。')
    lines += ['', '### 回答失败', '']
    if answers:
        failed = [record for record in answers['records']
                  if record['status'] != 'ok'
                  and record['category'] == 'answerable']
        lines += [f"- `{record['question_id']}`：状态 {record['status']}"
                  for record in failed] or ['- 无。']
    else:
        lines.append('- 未运行。')
    lines += ['', '### Agent 失败', '']
    if agent:
        lines += [f"- `{item['scenario']}` 第 {item['repeat'] + 1} 次："
                  f"{'；'.join(item['reasons'])}" for item in agent['failures']] or ['- 无。']
    else:
        lines.append('- 未运行。')
    lines.append('')
    return lines


def _limitations(retrieval: dict, answers: dict | None, agent: dict | None,
                 benchmark: dict | None) -> list[str]:
    return [
        '## 局限',
        '',
        '- 语料只有 7 条项目说明，没有合法获取的 3GPP 规范原文；结论只适用于这份语料。',
        '- 阶段三的 Qdrant + BGE-M3 与 LLM 回答链路不在本环境中，`dense`／`rerank` 是确定性'
        '基线（哈希词袋、词面重排），回答是抽取式基线；不能当作完整 RAG 的效果。',
        '- 题集只有 30 道测试题，差 1 道就是 3.3 个百分点；报告给出 Wilson 区间和逐题结果，'
        '测试集只跑了一次。',
        '- 开发集只做了四种检索模式的比较；块长 125／250／500 与术语表开关没有做，因为语料是'
        '固定的 7 条项目说明，重切块与术语表尚未实现。',
        '- Agent 场景用脚本化模型驱动：验证的是白名单、预算、租约、状态与注入防御，不是真实模型的'
        '工具选择质量；接入真实 LLM 后必须重跑本组场景。',
        '- 压测在本机便携 PostgreSQL/Redis 上进行，没有 Docker，绝对延迟不可迁移；只比较冷/热缓存'
        '和并发档位的相对关系。',
        '- 人工事实支持标注尚未复核：`annotations.jsonl` 是程序化首轮标注，报告中的支持率标为'
        '“自动标注”。',
        '',
    ]


def _hashes_match(frozen_path: Path, questions_path: Path,
                  scenarios_path: Path) -> bool:
    if not frozen_path.exists():
        return False
    frozen = json.loads(frozen_path.read_text(encoding='utf-8'))
    from .dataset import dataset_hash
    corpus = ROOT / 'data' / 'knowledge' / 'chunks.jsonl'
    return (frozen.get('questions_sha256') == dataset_hash(questions_path)
            and frozen.get('scenarios_sha256') == dataset_hash(scenarios_path)
            and frozen.get('corpus_sha256') == dataset_hash(corpus))


def _load_latest(runs: Path, name: str) -> tuple[dict | None, str | None]:
    """This run's file, else the newest earlier run's (for corpus-independent results)."""
    if (runs / name).exists():
        return _load(runs / name), runs.name
    earlier = sorted((item for item in runs.parent.iterdir()
                      if item.is_dir() and item.name < runs.name and (item / name).exists()),
                     key=lambda item: item.name)
    return (_load(earlier[-1] / name), earlier[-1].name) if earlier else (None, None)


def _load(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else None


def _row(label: str, counts: dict) -> str:
    numerator, denominator = counts['numerator'], counts['denominator']
    if denominator == 0:
        return f'| {label} | 0/0 | 无样本 | — |'
    low, high = wilson_interval(numerator, denominator)
    return (f'| {label} | {numerator}/{denominator} | {numerator / denominator:.3f} | '
            f'{low:.1%}—{high:.1%} |')


def _lang(languages: dict, lang: str) -> str:
    data = languages.get(lang)
    return '—' if not data else f"{data['recall']:.3f}（n={data['n']}）"


def _ms(segment: dict) -> str:
    if not segment['n']:
        return '—'
    return f"{segment['p50']:.1f} / {segment['p95']:.1f}"


def _rate(value: float | None) -> str:
    return '—' if value is None else f'{value:.2f}'
