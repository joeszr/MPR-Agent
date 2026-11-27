# 阶段一数值与环境审计

核对日期：2026-11-02（Asia/Singapore）。Task 1 已提交；Task 2 代码与验收完成，按用户要求由用户自行提交和推送。

## 环境与重组证据

- 修改前的系统 Python 3.12.10：重组测试 `2 passed`。
- 项目解释器：`E:\PyProject\MPR_python\.venv\Scripts\python.exe`，Python 3.12.10。
- 安装版本：NumPy 2.5.4、SciPy 1.18.1、Pydantic 2.14.2、pytest 9.2.0。
- 已按 `pyproject.toml` 完成 editable 安装，`pip check` 无依赖冲突。
- 新旧环境的 NumPy 版本相同，新环境的原始指纹测试也通过，因此保留 `reorg_before.json`，没有覆盖参考结果或制造无内容的重新标定提交。
- 依赖版本记录只说明本次实测环境，当前 pyproject 的版本范围不等同于依赖锁文件。
- pip 在用户 HTTP 缓存目录创建临时文件时卡住；禁用缓存后安装成功。沙箱临时目录拒绝部分 pytest/pip 操作，授权在沙箱外执行后通过。
- 已通过 PyCharm 设置界面选择 `Python 3.12 (MPR_python)`，路径为项目 `.venv\Scripts\python.exe`；本地 .iml 也已记录该 SDK。原 CP 运行配置原先指定另一个 Conda 环境，现已改为项目默认解释器（IS_MODULE_SDK=true）。旧终端会话不会被项目设置自动改写，后续使用新终端或显式调用 `.venv\Scripts\python.exe`。

## Task 1 交付与使用

`schemas.py` 定义 SimConfig、ExperimentRequest、Metric、TrialResult、SimResult。
输入限制为固定档、CP/DFT、4/16/64/256-QAM、HZW_HB、1—3 次试验，每实验 1—2 个配置。
RB 起点非负、数量至少 1，且分配末端不得超过 273；拒绝未知字段、错配阈值档及溢出的派生 seed。
测量中的 NaN/Inf 转为 null；非有限耗时直接拒绝。结果状态及原因仍由后续核心产生，Task 1 不执行新核心搜索。

```powershell
.venv\Scripts\python.exe -m pytest tests/sim -v
.venv\Scripts\python.exe -m rf_copilot.sim.baseline --cases tests/sim/fixtures/sim_cases.json --out tests/sim/fixtures/legacy_baseline.json --timeout 120
```

捕获器每个案例启动独立解释器，每次真实试验设置 MONTE_CARLO=1，使用 RandomState(seed+i)。
只有子进程修改旧模块全局；调用者的全局不受影响。120 秒是单案例上限，包含启动和导入；超时终止并回收子进程。
基线的 `captured` 表示已记录旧输出，不表示全部 RF 检查通过。

## 12 例捕获记录

以下耗时取自提交的 `legacy_baseline.json`，包含子进程启动、导入和计算，不是纯计算耗时，也不是稳定性能基准。

| 案例 | RB 起点/数量 | 状态 | 秒 |
|---|---|---|---:|
| cp_left_1 | 0/1 | captured | 1.688 |
| cp_right_1 | 272/1 | captured | 0.862 |
| cp_middle_12 | 120/12 | captured | 0.878 |
| cp_left_24 | 0/24 | captured | 0.975 |
| cp_right_24 | 249/24 | captured | 0.853 |
| cp_middle_50 | 100/50 | captured | 0.826 |
| invalid_rb | 273/1 | invalid | 0.579 |
| dft_non_smooth | 0/7 | skipped | 0.827 |
| partial_trials_fail_whole | 替身 | expected_only | 0.573 |
| all_checks_pass | 替身 | expected_only | 0.572 |
| evm_equal_limit | 替身 | expected_only | 0.578 |
| cp_ibe_not_evaluated | 替身 | expected_only | 0.572 |

六个真实 CP 案例均 seed=42、trials=1、256-QAM、HZW_HB。配置默认值完整保存于每条基线记录。
非法分配由新契约在子进程中拒绝，origin=contract_validation；这不是旧入口自身具有边界校验的证据。
DFT 案例实际调用旧入口并得到 None，标 skipped，不将它伪装为真实 0 dB。
四个替身仅保存 Task 2 所需的预期状态，未执行新搜索，也不计为真实仿真成功案例。

阶段二预算估算：本次六个 CP 单试验案例含启动的最大耗时约 1.69 秒；机械乘以 6 约 10.1 秒。
这仅说明小样本未显示 120 秒预算明显不足，不能证明其他配置、多试验或并发任务均满足预算。Task 2、阶段二还需实测。

## 已知数值口径及处置

| 问题 | Task 1 处置 | 后续 |
|---|---|---|
| 输出功率无绝对校准 | 标 dB_ref，参数档 reference_power_db_ref=None | Task 2 的 mpr_db 保持 None，待确定参考功率 |
| 旧功率与失败点检查结果混用 | 基线保留 legacy_check_counts，只将功率用于后续对照 | Task 2 保存同一成功工作点的功率与指标 |
| outputpower_last 在试验循环外初始化 | 保留原行为，记录部分试验失败的预期案例 | Task 2 禁止跨试验继承功率 |
| 搜索未使用 k_max 限幅 | 捕获进程以超时兜底，不修改旧搜索 | Task 2 加驱动上限和评估次数上限 |
| DFT 重采样循环无次数上限 | 单案例子进程超时兜底 | Task 2 限制为 100 次 |
| CP IBE 实际未评估 | 记录 expected_only/not_evaluated；不将旧 IBE 计数当测量证据 | Task 2 显式报告 not_evaluated |
| DFT 非 5-smooth 返回 None | 实测并标 skipped | Task 2 同样给出跳过原因和空功率 |
| SNR 噪声功率算出但未加噪 | 仅记录，保持兼容 | 不在本阶段修改噪声模型 |
| CP 长度为 IFFT 的 0.75 倍 | 固定档名称带 legacy | 等待原实验目的说明 |
| DFT QPSK 阈值 3.5% | 记录为实验阈值，不冒充规范要求 | 等待原实验目的说明 |
| EVM 恰等阈值 | 固化 fail、零裕量的预期 | Task 2 用独立解析测试验证 |
| ACLR/SEM/IBE 实现及 FFT/Welch 差异 | 只记录兼容行为 | 不宣称已完成 3GPP 正确性或认证验证 |

## 执行决策

- 在当前检出目录的 codex 分支实施，便于继续使用当前 PyCharm 项目。
- 按详细阶段计划在根目录创建 rf_copilot/，不采用旧设计中的 src/ 布局。
- 使用 python -m venv，绕过未识别解释器的 py 启动器。
- 拒绝 waveform/threshold 错配与 seed+i 溢出，避免后续计算使用不一致的实验条件。
- 新环境指纹已匹配，因此不重新标定；只有更换数值环境导致指纹变化时才考虑单独标定提交。

## 验证与审阅

- Task 1 契约测试先观察到 `ModuleNotFoundError: rf_copilot`，实现后通过。
- 基线测试先观察到缺少 baseline 模块，实现后通过。
- 独立审阅未发现 Critical 问题，发现参考功率字段类型偏离公开接口；补充测试观察到 `none_required` 后修正为有限 `float | None`。注册的固定档仍为 None，不擅自校准。
- 修正后完整测试：`37 passed in 10.43s`；task-done 最终验收为 `37 passed in 16.48s`，其中包括 Task 0 原始指纹测试。`pip check` 无冲突。
- 核心提交：c56a803；审阅修正：68f1ac4。分支 codex/task1-sim-contracts。未推送远程。

## Task 2 验收与处置

- 已提取两个主程序的 build_trial_signal / evaluate_drive。旧入口保留原检查短路顺序、随机流及历史结果语义；原始指纹两项仍通过，参考 JSON 未改。
- 新核心通过显式参数上下文调用提取函数，不赋值旧模块配置全局。测量接口返回 EVM 数值、ACLR 两侧值与功率，原 check_* 保留 0/1 包装。
- 新搜索保存最后成功点的整条 TrialResult，功率和指标来自同一点。步长 5、1、0.2 dB；CP 起点 -15；DFT 起点按功放模型取值（HZW_HB 为 -15，见 `rf_copilot/sim/dft.py` 的 `START_DB`），驱动上限 10 dB、最多 200 次评估，超限返回 error/search_limit、空功率。
- 每次试验独立 RandomState(seed+i)。任一试验失败，整体 error、汇总功率为空；全部成功才在线性域平均再转 dB。DFT 非 5-smooth 显式跳过；DFT 重采样上限 100，超限返回 error/resample_limit。
- CP IBE 为 not_evaluated。SEM 及 DFT IBE 目前仅保留旧布尔判定，没有伪造数值、阈值或裕量。EVM/ACLR 的非有限测量值为 null/error。功率为 dB_ref；参考功率缺失时 mpr_db=null，reason=reference_power_unavailable。
- Task 1 表中“Task 2 后续”各项现已按上述规则完成；噪声模型、CP 长度、实验阈值和 SEM/IBE 数学实现仍保留为兼容行为，不代表标准符合性验证。
- 最终完整验收：`.venv\Scripts\python.exe -m pytest -q --basetemp .pytest_cache/task2-final --tb=short` → **57 passed in 10.39s**。覆盖六例真实 CP 基线、搜索两类上限、无有效点、成功/失败混合试验、种子派生、全局隔离、EVM 边界、DFT 跳过及重采样上限。
- 独立只读审阅指出混合试验替身原先让第一次试验在所有驱动点通过，实际变成 search_limit；已改为仅 k<=-10 通过，并明确断言第一次试验成功。没有新增低概率防御分支。

### CLI 实测

两个命令均只跑 (0,1) 与 (120,12)，每例一次，seed=42、256-QAM、HZW_HB，输出严格 JSON，功率单位 dB_ref。

| 命令/配置 | 状态 | 功率 dB_ref | 驱动 dB |
|---|---|---:|---:|
| CP --smoke / (0,1) | pass | 27.3076705953 | 3.4 |
| CP --smoke / (120,12) | pass | 26.1480331641 | 4.0 |
| DFT --smoke / (0,1) | pass | 28.2367343763 | 3.2 |
| DFT --smoke / (120,12) | pass | 26.6837356449 | 3.8 |

**2026-11-26 更正：** 之前 DFT (120,12) 报 no_valid_point，原因是 DFT 搜索沿用了 MP1 的起点 -25 dB（旧脚本注释“MP1=-25, HZW=-15”）。HZW_HB 在低驱动下 EVM/IBE 不合格、响应不单调，从 -25 起步时第一步 -20 dB 就失败，搜索随即终止。现在起点按功放模型取值，HZW_HB 用 -15，(120,12) 在 3.8 dB 通过。旧入口 (0,12) 的非有限功率来自其默认 MP1 设置，与新核心无关。

### 本次决策边界

- 只支持当前固定参数档，不新增 TS 38.104 全配置表或标准符合性声明。
- 不增加通用异常吞噬、重试、配置回退等额外防御。底层 search 的使用前提是正评估预算和 start_db<max_db；内部调用固定满足。审阅复现了直接传 max_evaluations=0 会在无评估记录时失败，本次不扩展此内部函数的输入防御，遵守用户需先同意的要求。
- 没有执行 git add / commit / push，也没有改动原有 pytest-of-hp/ 未跟踪目录。Task 2 变更留给用户审阅和提交。

## 按用户要求精简额外检验（2026-11-02）

- 删除 baseline._read_cases 及其嵌套 reject_constant，取消额外的案例文件类型、重复 ID、kind、字段结构逐项校验；案例文件由项目固定维护，直接读取 JSON。
- 删除 baseline._worker 的宽泛异常兜底和预防性 stdout 捕获；非预期程序错误直接通过子进程退出状态体现。保留计划要求的非法 SimConfig 记录、单案例超时及子进程退出状态记录。
- 删除 capture 额外的 timeout_s 类型/范围预检查及父进程 OSError/ValueError 兜底。
- 删除 schemas._finite_or_none 独立辅助函数及类型转换异常兜底；计划要求的 NaN/Inf→None 在已有字段 validator 内直接完成。
- 删除额外的 engine_version 非空限制及对应测试参数。
- 删除计划外的 tests/sim/test_baseline.py；保留 .md 指定的契约、引擎、指标、基线对照和重组指纹测试。基线捕获改用 CLI 实测验收。
- 保留实际输入契约的一致性约束（阈值档与波形匹配、派生 seed 能被 RandomState 接受），它们不增加独立检验函数；固定预算、RB 范围、非有限测量状态、搜索上限和重采样上限保持。
- 精简后完整测试 **47 passed in 3.68s**。12 例 CLI 捕获成功，六例 CP 功率与原基线一致；CP smoke 为 pass/pass，DFT 为 pass/error(no_valid_point)，与精简前一致。
- 原始参考指纹和 legacy_baseline.json 未改写；新的验收捕获文件位于 outputs/phase1-trim/。未暂存、提交或推送。
