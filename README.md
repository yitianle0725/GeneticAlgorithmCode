# IEMOEC：可复现的多目标进化优化实验平台

CLI 默认把算法结果存放到 `results/algorithms/`，实验批次保存清单、失败记录及统计报告。
更换 `--run-name` 不会重跑已经完成的同配置任务，汇总与绘图命令保持不变。
复用条件和旧结果导入规则见第 10 节。

## 导师流程版 IE-MOEO

导师流程版使用独立的 `src/ie_moeo_experiment/` 和 `scripts/run_ie_moeo.py`，默认使用 6 个起源者。
以总种群规模 120 为例，`teacher_v2` 每轮每岛保留 1 个原起源者，再自变异生成 19 个个体。
从这 20 个个体中通过岛内非支配等级锦标赛选亲本，做 SBX 和多项式变异产生 20 个后代。
对合并后的 40 个候选做非支配排序，从第一层等概率选出 1 个代表作为本岛下一轮的起源者。
每个完整轮次有 114 个新扩群个体和 120 个新后代，新增评价共 234 FE。
历史对照 `teacher_v1` 每岛生成 20 个新的扩群个体，从 20 个后代的第一非支配层选代表。
变量内部映射到 `[-1,1]`，扰动幅度为 `1/6`。
SBX 交叉概率为 1、分布指数为 30，逐变量变异概率为 `1/d`、分布指数为 20。

第一阶段结束后，只取最后一轮的代表进行一次逐坐标组合。6 个代表、3 个变量时枚举 216 个坐标来源，
超过上限时按种子采样不重复的来源索引，保留各原代表。候选按决策向量去重，复用原代表的目标值，
评估其他候选并输出第一非支配层。这个输出定义使 CEC2020 中被全局支配的局部 PS 覆盖成为需要单独观察的现象。

FE 统一计入起源者、每轮扰动个体、交叉变异后代和组合中新评价的候选。默认先预留组合可能需要的新评价次数，
优先安排完整局部轮次。若余量足以让各岛各组成至少两个亲本候选并评价两个后代，则运行最后一个缩小的轮次。
指定 `--local-rounds` 时使用完整轮次。有限盒约束内支持连续变量，评价总数可能因去重和轮次分配略低于上限。

在仓库根目录运行，Python 环境使用 `requirement.txt` 的依赖。下面的 toy 命令执行三轮局部搜索，便于逐条核对日志。

```powershell
python scripts/run_ie_moeo.py run --suite toy --algorithms teacher_v2 --local-rounds 3 --max-evaluations 918 --batch teacher_v2_toy --debug
python scripts/run_ie_moeo.py run --suite standard --preset pilot --batch teacher_standard_pilot --workers 4
python scripts/run_ie_moeo.py report --batch teacher_standard_pilot
python scripts/run_ie_moeo.py plot --batch teacher_standard_pilot
```

### 阶段一的扰动半径对照

`teacher_v2_late_radius` 沿用 `teacher_v2` 的岛内选拔和末轮组合。扣除起源者初始化和组合预留后，
以阶段一实际可用的局部 FE 计算进度。每轮开始时统一设置各岛的扩群半径，前 70% 保持初始半径，
随后线性递减，最后一轮达到初始半径的四分之一。正式配置即从 `1/6` 缩到 `1/24`。

```powershell
python scripts/run_ie_moeo.py run --suite standard --preset formal --problems dtlz1 dtlz3 dtlz7 --objectives 3 4 5 --algorithms teacher_v2 teacher_v2_late_radius --phase-one-trace --batch teacher_v2_radius_ablation --workers 4
python scripts/run_ie_moeo.py stage-one --batch teacher_v2_radius_ablation
```

阶段一对照使用相同的 21 个种子和 FE。`--phase-one-trace` 为两组新增相同的诊断，记录当前代表和阶段一累计评价解的 IGD+，
并在末轮组合开始前强制记录一个检查点。`stage-one` 在批次的 `stage_one/` 下输出中位数收敛曲线及配对统计。
旧版固定半径结果不含累计评价解和组合前的检查点，因此这个对照单独运行固定半径组。

### 正式测试集配置

标准组的正式配置覆盖 DTLZ1–7 和 WFG1–9，目标数为 3、4、5，种群规模为 120，FE 上限为 48,000。
每个场景使用 21 个种子 `1001–1021`，默认比较导师流程版、NSGA-II、NSGA-III 和 RVEA。
CEC2020 使用 24 个原始实例及其原始目标数，默认比较导师流程版和 NSGA-II。将官方 ZIP 存到
`data/cec2020/CEC2020 MMO test problems.zip`，或显式指定 `--cec-archive`。正式运行前可先检查任务清单。
[CEC2020 官方测试集和参考数据](https://github.com/P-N-Suganthan/2020-Multimodal-Multi-Objective-Benchmark)

```powershell
python scripts/run_ie_moeo.py run --suite standard --preset formal --algorithms teacher_v2 teacher_v1 nsga2 nsga3 rvea --batch teacher_v2_standard_formal --workers 4 --dry-run
python scripts/run_ie_moeo.py run --suite cec2020 --preset formal --cec-protocol rhea --algorithms teacher_v2 teacher_v1 nsga2 --batch teacher_v2_cec2020_formal --workers 4 --dry-run
```

CEC2020 的 `--cec-protocol rhea` 取 RHEA 论文的 `N=400×Nps` 和 `MaxFE=10000×Nps`，默认的 `official`
取官方示例的 `N=200×Nps`，FE 上限相同。`Nps` 为该实例的全局与局部 PS 数量之和。正式配置用同一组 21 个种子。
CEC 使用官方 PS/PF 和 HV 参考点。HV 由 pymoo 按实际目标数计算，支持三目标体积。
标准组用固定种子生成参考点，并按参考 PF 在目标空间归一化。
汇总提供 IGDX、IGDF、IGD+、1/PSP、1/HV。1/PSP 仅用于 CEC，倒数无定义时填 N/A，同时保留有效次数。

### CEC2020 专用对照

以下命令在同一批次比较递减半径版、固定半径版、原版、NSGA-II 与六种专用对照。正式设置沿用
RHEA 论文的种群和 FE 口径，既有同配置结果会自动复用。NSGA-II 用于提供常规多目标参照。

| 命令名称 | 源码与运行环境 |
| --- | --- |
| `mo_ring_pso_scd` | 官方 CEC ZIP 自带原作者实现，可用 GNU Octave 或 MATLAB |
| `trimoeatar`, `hrea` | PlatEMO，需 MATLAB 和 Statistics and Machine Learning Toolbox |
| `cpdea`, `dneal`, `mmoea_dc` | 作者源码，需 MATLAB 和 Statistics and Machine Learning Toolbox |
| `cea_les`, `rhea` | 需取得可执行的原作者源码，分别放入 `data/cec2020/cea_les/CEA_LES.m` 与 `data/cec2020/rhea/RHEA.m`，入口须为 PlatEMO 的 `ALGORITHM` 子类 |

首次准备源码时运行以下命令。已有源码目录可直接使用。

```powershell
git clone https://github.com/BIMK/PlatEMO.git data/cec2020/platemo
git -C data/cec2020/platemo checkout e2d58cb4850acf1af5c48dffb669e86e9a89da9e
git clone https://github.com/yiping0liu/CPDEA.git data/cec2020/cpdea
git -C data/cec2020/cpdea checkout 24d0f77ab70e661aaeb505142b6db073387eaf29
git clone https://github.com/yiping0liu/DNEA.git data/cec2020/dneal
git -C data/cec2020/dneal checkout c02480d26a210a385e48cb9bf60918a9e39d5b3e
git clone https://github.com/wulinszu/MMOEA-DC.git data/cec2020/mmoea_dc
git -C data/cec2020/mmoea_dc checkout ff2e2d70722c87362521aca5c0e2d64c39e73e15
```

```powershell
$algorithms = @('teacher_v2_late_radius','teacher_v2','teacher_v1','nsga2','mo_ring_pso_scd','trimoeatar','cpdea','dneal','mmoea_dc','hrea')
python scripts/run_ie_moeo.py run --suite cec2020 --preset smoke --cec-protocol rhea --problems mmf1 mmf14 --algorithms $algorithms --batch cec2020_mmop_smoke --workers 2 --max-evaluations 4000
python scripts/run_ie_moeo.py run --suite cec2020 --preset formal --cec-protocol rhea --algorithms $algorithms --batch cec2020_mmop_formal --workers 2
python scripts/run_ie_moeo.py report --batch cec2020_mmop_formal
```

MATLAB 可通过 `PATH` 或 `--cec-matlab "C:\Program Files\MATLAB\R2025b\bin\matlab.exe"` 指定。Ring PSO 默认优先使用
MATLAB，显式设置 `--cec-octave` 可单独为 Ring PSO 选择 GNU Octave。`--dry-run` 显示各专用对照的执行引擎和路径。
运行中可从 Ring PSO 的 `native.log` 查看实际 FE。更换引擎时使用新批次名，已完成且指纹一致的结果会跨批次复用。
取得 CEA-LES 和 RHEA 的兼容源码后，将 `cea_les` 和 `rhea` 加入 `$algorithms`，并用新批次名。
`--cec-protocol rhea` 控制共享预算，`--algorithms rhea` 调用 RHEA 算法入口。

专用对照直接用原生输出计算指标，保留算法有意返回的局部帕累托解。`native.log` 保留运行日志，
`report/evaluation_budget.csv` 列出实际 FE 和少用预算的次数。CPDEA 和 DNEA-L 适配了 PlatEMO 的遗传算子签名。
MMOEA/DC 将作者仓库中未解析的四参数环境选择调用接到同仓库提供的三参数函数。
TriMOEA-TA&R 将变量分析实际使用的 FE 计入预算，为末轮重组保留评估空间，候选超额时按种子抽样。

每张指标表按实例和算法给出均值、标准差和最优加粗，附秩和检验的胜负记号和 Holm 校正。绘图选取最接近
中位数的一次运行（CEC 按 IGDX，标准组按 IGD+），同一种子的解绘制为 PS 和 PF 两行，同一实例中的算法共享坐标尺度。

单次任务写入 `results/ie_moeo/runs/<算法>/<实例>/seed_<种子>/<配置指纹>/`。终端按 `[已处理/总数][单次优化用时][完成]` 打印任务，
批次目录保留冻结清单、批次日志和失败记录。单次 `run.log`、`history.csv` 和 `round_diagnostics.csv` 可核对
阶段、实际 FE、组合来源数和去重后的候选数。重新运行同一批次会续跑失败或未完成的任务。
跨批次同一配置复用已完成的结果，单独修改起源者数量、局部轮数、扰动范围或组合上限仍可复用同配置基线。
pymoo 的 `Callback` 提供基线进度，文件日志使用 Python 标准库 `logging`。
[pymoo 回调文档](https://pymoo.org/interface/callback.html)

## MATLAB / PlatEMO 原生实验

新实验可从 PowerShell 调用 MATLAB，直接运行 PlatEMO 中的 `IEMOEO < ALGORITHM`。同一个 MATLAB 进程
负责求解、评价计数和汇总。`data/cec2020/platemo/PlatEMO` 使用上文的 PlatEMO 检出目录，IE-MOEO 自有代码
位于 `src/ie_moeo_platemo`。已有 Python 批次可按原命令读取和继续。

```powershell
$matlabExe = 'E:\Matlab\R2025b\bin\matlab.exe'
& $matlabExe -wait -batch "addpath('scripts'); run_ie_moeo_platemo(suite='standard',batch='platemo_standard_smoke',population=60,budget=1200);"
& $matlabExe -wait -batch "addpath('scripts'); run_ie_moeo_platemo(suite='cec2020',batch='platemo_cec_smoke',population=60,budget=1200);"
```

标准组冒烟覆盖 DTLZ2、WFG4 和五种算法，包括 AGE-MOEA-II。CEC2020 冒烟覆盖 MMF1、MMF14，使用官方
目标函数、参考 PS/PF 和 HV 参考点。`preset='pilot'` 默认使用种子 `1:5`，`preset='formal'` 覆盖选定套件的全部
问题并使用种子 `1001:1021`。标准组的 pilot 和 formal 默认取 3、4、5 个目标。`dryRun=true` 预览任务清单。

可以通过 `algorithms=["teacher_v1","teacher_v2","IEMOEO_v2.1"]` 比较三个 IE-MOEO 变体。`IEMOEO_v2.1`
是后期递减半径版的正式名称，旧参数 `teacher_v2_late_radius` 对应同一算法和缓存，终端与新汇总表使用正式名称。
还可以指定 `problems`、`seeds`、`population`、`budget`。IE-MOEO 另支持 `founderCount`、`expansionRadius`、
`maxCombinationCandidates`、`localRounds`、`crossoverProbability`、`crossoverEta`、
`mutationProbabilityPerVariable` 和 `mutationEta`。

每次运行在 `results/ie_moeo_platemo/runs/` 保存决策、目标、实际 FE、指标和 IE-MOEO 的局部轮次与末轮组合统计。
批次目录保存 `runs.csv` 和按算法、问题和目标数分组的 `summary.csv`。同配置可跨批次复用，修改配置后使用新批次名。
默认 `workers=1` 顺序执行。装有 Parallel Computing Toolbox 时，`workers=2` 使用两个 MATLAB 工作进程，按完成顺序
打印进度。续跑先加载已完成任务，再把余下任务交给工作进程。指定的预算是 FE 上限，NSGA-III、RVEA 等方法可能根据参考方向调整实际种群，
下一个完整操作超出预算时保留最后完整种群。`actual_population`、`actual_fe` 和 `termination` 用于核对这些差异。

CEC2020 的官方数据按压缩包指纹缓存到 `data/cec2020/cache/archives/`，开跑前检查 24 道题的目标函数和参考 PS/PF。
已校验的 PlatEMO HREA 版本使用矩阵化环境选择，并在档案删点时复用邻居距离。`runs.csv` 的 `execution` 标记本批次
新跑或复用，`solver_variant` 标记 HREA 的实现。复用行的耗时取自原运行，比较加速效果时应区分这些记录。

九算法 CEC2020 正式批次可以用以下命令续跑，已有结果继续复用。档案加速后，本机的代表任务在工作池启动后以两个进程运行更快。

```powershell
$matlabExe = 'E:\Matlab\R2025b\bin\matlab.exe'
$methods = "string({'IEMOEO_v2.1','nsga2','nsga3','rvea','mo_ring_pso_scd','trimoeatar','dneal','mmoea_dc','hrea'})"
& $matlabExe -wait -batch "addpath('scripts'); run_ie_moeo_platemo(suite='cec2020',preset='formal',cecProtocol='rhea',batch='platemo_cec_9alg_formal',algorithms=$methods,workers=2);"
```

PlatEMO 原生实现沿用独立孤岛进化、代表选择、半径递减和一次末轮组合。随机数流与 SBX、PM 的实现细节随平台变化，
正式对比应使用同一原生批次的结果。标准组采用 PlatEMO 的 PF 参考采样，IGDX 和 1/PSP 在没有相应 PS 指标定义的
实例上留空。HV 使用共享参考点，四个及以上目标采用 PlatEMO 的 Monte Carlo 估计。

## IEMOEC 历史实验

本项目基于 **Python 3.12+** 与 **pymoo 0.6.2**，用于研究和验证多目标极值组合算法
IEMOEC（Independent Evolution and Multi-objective Extremum Combination）。代码库同时提供
NSGA-II、NSGA-III、MOEA/D-TCH、MOEA/D-PBI、RVEA、C-TAEA 和 AGE-MOEA2-Stable 等公共基线，
统一问题、初始化、种群规模、函数评价预算、指标和统计流程。

截至 2026-09-21，项目已经完成：

- 7 种算法、16 个 DTLZ/WFG 问题、5 个目标数、30 seeds、`400N` FE 的正式实验；
- `16800/16800` 个正式任务成功，0 failures；
- S2、S3-Memory、S3-Hybrid、S3-Elite 及核心机制消融；
- 忠实实现原始思想的独立 S4 原理验证版本（algorithm schema 10）；
- S3-Elite 运行热点优化，以及 2400 项单线程干净计时实验。

当前应区分两条研究线：

- **S3-Elite**：当前性能版本，用于与现有 many-objective 算法进行正式比较。
- **S4**：原理验证版本，用于审计“亲本选择、极值组合、独立进化”是否按原始文字实现；
  它不是 S3-Elite 的性能升级版。

## 1. 当前实验结论

### 1.1 S3-Elite 的正式表现

正式实验覆盖 DTLZ1–7、WFG1–9，`M=3/5/8/10/15`，每场景 30 seeds。
按 80 个“问题 × 目标数”场景的 IGD+ 中位数排名：

| 算法 | 平均排名 | 场景第一数 |
|---|---:|---:|
| RVEA | **2.700** | **29/80** |
| S3-Elite | **3.125** | 11/80 |
| NSGA-III | 3.150 | 7/80 |
| AGE-MOEA2-Stable | 3.462 | 11/80 |
| MOEA/D-PBI | 4.212 | 17/80 |
| NSGA-II | 5.662 | 2/80 |
| MOEA/D-TCH | 5.688 | 3/80 |

Friedman 检验为 `χ²=156.41, p≈3.4×10⁻³¹`。合理结论是：

> S3-Elite 具有明确竞争力，综合排名第二，与 NSGA-III 接近；它明显优于 NSGA-II 和
> MOEA/D-TCH，对 AGE-MOEA2-Stable、MOEA/D-PBI 总体占优，但尚未整体超过 RVEA。

S3-Elite 在 DTLZ5/6/7、WFG3/4 上表现突出；主要弱项是 DTLZ1–4、WFG6/9、M=3，
以及相对 NSGA-III、RVEA 不足的全局方向覆盖。完整分析见
[第二次 formal 实验报告](docs/第二次formal实验0920.md)。

### 1.2 运行效率优化

方向记忆候选缓存、批量方向标量化、向量化诊断和轻量个体复制已经实现，且未改变算法语义。
优化后的 `timing_optimized_s3_elite`：

- `2400/2400` 成功，0 failures；
- 与优化前正式结果逐任务比较，IGD+、GD+、HV、Spacing、方向覆盖等指标完全一致；
- 相对旧 formal 记录，算法累计时间由 `124.12 h` 降至 `39.80 h`；
- 与旧单线程干净计时的 27 个公共场景比较，单位 FE 几何平均加速约 `1.42×`，
  即单位 FE 耗时约下降 `29.8%`。

旧 formal 包含历史指标回调并可能存在多进程资源竞争，因此不能把 formal 记录中的约 3 倍差距
全部解释为代码优化。论文报告算法时间时，应使用 `--workers 1 --timing-only` 的干净计时结果。

### 1.3 三个研究问题目前的证据

| 研究问题 | 当前证据 | 当前判断 |
|---|---|---|
| 独立进化能否替代 Crowding Distance？ | S2、NoIsolation 及 A–I 控制实验 | 尚不能证明普遍替代；隔离与共享在部分总体结果上近似 |
| 极值组合是否改善全局探索？ | NoRecombination、不同 pairing、来源贡献与 HV | 重组对覆盖/HV 有积极证据，但不是普遍的 IGD+ 改善 |
| 独立子种群是否缓解 many-objective 选择压力？ | M=8/10/15、方向覆盖、S3 方向记忆实验 | 部分困难前沿有效，但 M15 和规则前沿仍不稳定 |

因此，现阶段可以主张“机制具有研究价值并形成有竞争力的算法”，不能主张三个问题都已被肯定证明，
也不能主张 S3-Elite 普遍优于全部强基线。

## 2. 环境安装

推荐使用独立 Conda 环境：

```powershell
conda create -n moo python=3.12
conda activate moo
python -m pip install -r requirement.txt
python -c "import pymoo; print(pymoo.__version__)"
```

主要依赖包括 NumPy、SciPy、Matplotlib、pymoo、Numba 和 Pydantic。
项目要求 `pymoo>=0.6.2,<0.7`；AGE-MOEA2 需要 `numba>=0.59`。

运行测试：

```powershell
python -m unittest discover -s tests -v
```

测试集覆盖跨批次结果复用、历史基线导入、公共初始化、FE 审计、约束指标、feasibility-first、
S2/S3 结构、S4 封闭谱系、有限邻域资格检查、坐标继承、schema 隔离和断点续跑。

## 3. 快速开始

所有批次都建议先运行 `--dry-run`，核对任务数、variant、schema、MaxFEs 和输出目录，
确认后再去掉 `--dry-run`。

以下命令运行 7 个算法的最小冒烟实验：

```powershell
python scripts/run.py --preset benchmark_smoke `
  --iemoec-variant s3_elite `
  --workers 4 `
  --run-name smoke_s3_elite `
  --dry-run
```

确认显示 7 项后正式运行：

```powershell
python scripts/run.py --preset benchmark_smoke `
  --iemoec-variant s3_elite `
  --workers 4 `
  --run-name smoke_s3_elite
```

运行结束会输出：

```text
完成=<数量> 跳过=<数量> 失败=<数量> | <结果目录>
```

相同配置可以安全续跑，也可以换 run name 复用已经完成的算法任务。配置发生变化时必须更换
`--run-name`；即使指定 `--force`，也不允许把不同 algorithm schema 或 metric schema 混入同一目录。

约束第一阶段的 48 项冒烟实验已经固化为独立 preset，并会自动选择
`s3_elite_constrained`（algorithm schema 11，标签 `IEMOEC-C`）：

```powershell
python scripts/run.py --preset constrained_smoke `
  --workers 4 `
  --run-name constrained_smoke_schema11 `
  --dry-run
```

确认任务数为 48 后去掉 `--dry-run`。后续两阶段分别使用 `constrained_pilot`
（960 项，seeds 1–5，`200N`）和 `constrained_formal`（5760 项，seeds 31–60，`400N`）。
约束 preset 不包含 MOEA/D，因为 pymoo 0.6.2 的 MOEA/D 明确不支持约束问题。

第二阶段先核对 960 项清单，再启动可断点续跑的 pilot：

```powershell
python scripts/run.py --preset constrained_pilot `
  --workers 4 `
  --run-name constrained_pilot_schema11 `
  --dry-run

python scripts/run.py --preset constrained_pilot `
  --workers 4 `
  --run-name constrained_pilot_schema11
```

完成后执行：

```powershell
python scripts/summarize.py results/constrained_pilot_schema11 --target IEMOEC
```

除通用 `summary.csv`、Wilcoxon–Holm 和 Friedman 输出外，约束实验还会生成
`constraint_summary.csv` 与 `feasibility_comparison.csv`。前者保留无可行解运行并汇总
可行成功率、最终可行率、CV 和首次可行 FE；后者按相同 seed 比较算法的可行性胜负。
无可行解运行不会被插补为虚构的 IGD+。

## 4. 公平实验口径

平台遵循以下共同规则：

- baseline、IEMOEC 在相同问题和目标数下使用相同参考方向数 `N`；
- 每个 problem、M、seed 共享同一份确定性初始决策向量；
- 所有算法严格消耗相同 MaxFEs，不使用 IGD/HV 早停；
- 正式实验不为 IEMOEC 提供额外 PF 后处理；
- 低维计算精确 HV，高维使用固定公共采样的 Monte Carlo HV；
- 主指标为 IGD+ 和 HV，补充 GD+、Spacing、ONVG、非支配比例、方向覆盖和运行时间；
- 每个任务保存初始化哈希、实际 FE、种群规模、算法/指标 schema 和运行时间分解。

默认参考方向对应的公共种群规模与预算如下：

| M | N | pilot `200N` | formal `400N` |
|---:|---:|---:|---:|
| 2 | 100 | 20000 | 40000 |
| 3 | 91 | 18200 | 36400 |
| 4 | 84 | 16800 | 33600 |
| 5 | 210 | 42000 | 84000 |
| 8 | 120 | 24000 | 48000 |
| 10 | 220 | 44000 | 88000 |
| 15 | 120 | 24000 | 48000 |

推荐使用 `--evals-per-pop` 指定预算。显式使用 `--max-fes` 时，它必须能被相应的公共种群规模整除。

## 5. IEMOEC 版本谱系

| variant | schema | 作用与关键结构 |
|---|---:|---|
| `v0` | 0 | 旧版小 origin、单祖先扩岛和旧 FE 调度，仅供追溯 |
| `s1` | 1 | 多祖先建岛，保留旧调度，仅供结构对照 |
| `candidate` | 2 | 公共完整 N、固定批次和单次外层 survival |
| `s2` | 3 | axis/random、2M 子群、75/25 局部/重组预算、NSGA-III survival |
| `s2_no_isolation` | 4 | 使用共享父代池的去隔离控制 |
| `s3_memory` | 5 | 在 S2 上增加持久方向微种群 |
| `s3_hybrid` | 6 | 50/25/25 的隔离、共享、重组三来源繁殖 |
| `s3_elite` | 7 | 当前性能版本：S3-Hybrid + 方向收敛精英保护 |
| `s3` | 8 | 增加贡献驱动的自适应来源预算，实验上未取代 S3-Elite |
| `principle` | 9 | 第一版忠实原理实现；存在等待全部谱系合格的调度缺陷 |
| `s4` | 10 | 当前原理验证版：异步资格触发、多尺度有限邻域检查 |
| `s3_elite_constrained` | 11 | IEMOEC-C：S3-Elite + 统一 feasibility-first 约束处理 |

普通 preset 的 CLI 默认 variant 仍是 `s2`，目的是保持旧命令兼容；约束 preset 会自动选择
`s3_elite_constrained`。运行无约束当前性能版本时必须显式写：

```text
--iemoec-variant s3_elite
```

### 5.1 S3-Elite 性能架构

S3-Elite 的每轮主要流程是：

1. 用公共完整种群初始化；
2. 按方向维护跨轮次的独立微种群记忆；
3. 将本轮 FE 按 50% 隔离繁殖、25% 共享繁殖、25% 跨方向重组分配；
4. 合并旧种群、方向记忆和三类后代并按决策向量去重；
5. 从前两个非支配层为各方向提取收敛精英；
6. 保护方向精英，再使用 NSGA-III survival 补齐公共种群；
7. 记录来源存活、方向改进、方向记忆周转和覆盖等诊断信息。

S3-Elite 是工程性能版本。它包含共享繁殖、方向记忆和参考方向 survival，因此不能被描述为对原始
“完全封闭独立进化流程”的逐字实现。

### 5.2 S4 原理验证架构

S4 单独实现原始思想：

1. 只随机生成约 `P=N/5` 个起源者；
2. 每个起源者单独扩展为带谱系编号的小种群；
3. 小种群之间不迁移、不共享亲本，各自在内部交叉、选择和变异；
4. 局部停滞后执行可审计的多尺度有限邻域检查；
5. 只有通过检查的不同谱系代表才有资格作为组合亲本；
6. 通过坐标继承和变异产生混血后代；
7. 只对本轮混血后代做非支配等级选择，形成下一轮起源者。

有限邻域检查只是指定半径和有限方向下的数值证据，不是导数、KKT 或数学极值证明；坐标继承也
不保证子代是驻点。详细约定、已知限制和审计字段见
[原理验证版本说明](docs/原理验证版本0914.md)。

## 6. 实验预设

| preset | 用途 | 默认规模 |
|---|---|---:|
| `smoke` | 最小正确性检查 | 1 problem × 1 M × 1 seed |
| `pilot` | DTLZ1–4 初步实验 | 4 × 3 × 5 |
| `benchmark_smoke` | 7 算法冒烟 | 7 项 |
| `benchmark_pilot` | 16 问题、M=3/5/10、7 算法 | 1680 项 |
| `structure` | 结构消融代表集 | 每算法/variant 120 项 |
| `mechanism` | 7 个机制代表问题 | 每算法/variant 105 项 |
| `s3_development` | S3 高维开发集 | 每 variant 100 项 |
| `formal` | 16 问题、5 个 M、30 seeds、7 算法 | 16800 项 |
| `custom` | 完全自定义 | 由命令参数决定 |

查看所有参数：

```powershell
python scripts/run.py --help
```

## 7. 正式实验复现

一次性复现全部正式实验会生成 16800 项：

```powershell
python scripts/run.py --preset formal `
  --iemoec-variant s3_elite `
  --workers 4 `
  --run-name formal_full_s3_elite `
  --dry-run
```

确认显示 `实验任务: 16800` 后去掉 `--dry-run`。为了断点管理和避免修改 IEMOEC 后重跑固定
baseline，也可以每种算法独立运行。例如：

```powershell
python scripts/run.py --preset formal `
  --algorithms IEMOEC `
  --iemoec-variant s3_elite `
  --workers 4 `
  --run-name formal_s3_elite_400n_schema5 `
  --dry-run
```

该命令应显示 2400 项。六个正式 baseline 使用相同形式，将 `--algorithms` 和 `--run-name`
分别替换为：

| `--algorithms` | 推荐 run name |
|---|---|
| `NSGA2` | `formal_nsga2_400n_schema5` |
| `NSGA3` | `formal_nsga3_400n_schema5` |
| `MOEAD` | `formal_moead_tch_400n_schema5` |
| `MOEADPBI` | `formal_moead_pbi_400n_schema5` |
| `RVEA` | `formal_rvea_400n_schema5` |
| `AGEMOEA2STABLE` | `formal_age_stable_400n_schema5` |

`MOEAD` 表示 Tchebycheff 分解；`MOEADPBI` 表示 `PBI(theta=5.0)`。
正式比较使用 `AGEMOEA2STABLE`，不能把旧 `AGEMOEA2` 结果混入其中。

## 8. 干净计时

干净计时必须单进程运行，避免任务之间争抢 CPU，并关闭算法执行期间的历史指标回调：

```powershell
python scripts/run.py --preset formal `
  --algorithms IEMOEC `
  --iemoec-variant s3_elite `
  --timing-only `
  --workers 1 `
  --run-name timing_optimized_s3_elite `
  --dry-run
```

`metrics.json` 会分别保存：

- `algorithm_runtime_seconds`；
- `metric_runtime_seconds`；
- `io_runtime_seconds`；
- `total_runtime_seconds`。

只有 `algorithm_runtime_seconds` 适合用于算法内核时间比较。普通多进程 formal 的时间适合估算实验成本，
不应作为严格的算法效率结论。

## 9. 自定义实验

```powershell
python scripts/run.py --preset custom `
  --algorithms NSGA3 RVEA AGEMOEA2STABLE IEMOEC `
  --problems dtlz2 dtlz5 wfg3 wfg9 `
  --objectives 3,5,8,10,15 `
  --seeds 31-35 `
  --evals-per-pop 400 `
  --iemoec-variant s3_elite `
  --workers 4 `
  --run-name s3_elite_confirmation_seeds31_35 `
  --dry-run
```

当前 1–30 seeds 已经用于发现 S3-Elite 的优势和弱点。若基于这些结果开发 S3.1，建议冻结算法后
使用新 seeds（例如 31–60）或独立问题集做确认实验，避免只在开发数据上报告改进。

常用参数：

- `--dry-run`：只生成并展示任务清单；
- `--force`：显式强制重跑所选算法，绕过共享结果复用和旧结果导入；
- `--result-store`：自定义共享算法结果库，默认 `results/algorithms`；
- `--run-name`：固定输出批次名，支持断点续跑；
- `--workers`：任务级并行数；
- `--evals-per-pop`：设置 `MaxFEs=N×倍数`；
- `--timing-only`：关闭历史指标回调；
- `--no-recombination`：关闭重组，用于机制消融；
- `--iemoec-survival`：选择 `rank`、`rank_crowding` 或 `nsga3`；
- `--pairing-strategy`：设置方向/决策空间配对策略；
- `--isolated-fe-ratio`、`--shared-fe-ratio`：覆盖 S3 来源预算；
- `--direction-memory-capacity`：覆盖方向微种群容量；
- `--principle-*`：设置 S4 局部代数、停滞、探测半径和容差。

S4 会拒绝 S2/S3 专属的共享繁殖、参考方向 survival、状态保留等参数，防止原理版本被旧机制污染。

## 10. 输出与审计

```text
results/
  algorithms/
    NSGA2/
      DTLZ2/
        M3/
          seed_001/
            FE36400_<配置与实现摘要>/
              config.json
              metrics.json
              history.csv
              final_population.csv
              storage_identity.json
    NSGA3/
    MOEAD/
    MOEADPBI/
    IEMOEO/
  <run-name>/
    experiment_manifest.json
    failures.json
    summary.csv
    figures/
```

每个 `seed_001` 表示一次具体随机种子，而不是总种子数量。增加到 30 个 seed 后，已有的
seed 不会重跑；增加目标数或问题时，也只计算缺失的任务。

FE 预算、实际使用的算法参数、指标与历史记录参数、schema、实现摘要及依赖版本共同决定
是否可复用。`200N` 与 `400N`、不同指标采样量、普通运行与 `--timing-only` 分开保存。
公共 baseline 不把 IEMOEC 的 variant 或参数纳入复用条件，因此改进 IEMOEO 或切换
IEMOEC 对照版本都不会使这些 baseline 失效。自定义算法自己的源码变化会生成新目录。
修改公共算子、问题定义或指标等共享实现时，相关结果会重新计算。

首次请求某个 baseline 时，程序会读取同一个 `--output-root` 下的旧批次清单，寻找原结构
`<run-name>/<问题>/M<目标数>/<算法>/seed_<编号>` 的结果。只有配置、schema、实际 FE
和必要文件完整匹配才会复制到共享结果库，并打印“导入旧结果”；原目录和数据保持不变。
旧结果没有源码/环境摘要，因此历史导入依据已有 schema 与配置，
`storage_identity.json` 会记录来源并标注未验证历史实现。IEMOEC/IEMOEO 的旧结果不自动导入，
避免把曾经改过但没有提升 schema 的实现误认为当前版本。

结果已经迁入后，后续批次直接读取共享目录。没有 manifest 的历史目录不自动导入，可先用
`scripts/create_manifest.py` 补齐清单。旧批次仍可按原命令汇总和绘图。旧批次改用新存储格式时，
请使用新的 `--run-name`，以保留原有审计清单。

例如，使用已经运行过的 seeds 1–30，对全部算法建立新的比较批次：

```powershell
python scripts/run.py --preset formal `
  --algorithms NSGA2 NSGA3 MOEAD MOEADPBI RVEA AGEMOEA2STABLE IEMOEC IEMOEO `
  --iemoec-variant s3_elite `
  --objectives 3,4,5,8,10,15 --seeds 1-30 `
  --workers 4 --run-name compare_iemoeo_v2 --dry-run
```

核对后去掉 `--dry-run`。已具备相同预算及配置的 baseline 会导入/跳过；以前没跑过的
四目标或其他缺失场景会补算。以后改进 IEMOEO 后，使用新批次名执行同一组算法，
即可在复用 baseline 的同时重新测试 IEMOEO，并生成完整比较报告。
如果只想执行 IEMOEO，可指定 `--algorithms IEMOEO`，但该批次报告也只包含 IEMOEO。
换成 seeds 31–60 时，由于属于新任务，baseline 也需要补算。

运行信息使用 `[已处理/总任务][完成]`、`[已处理/总任务][跳过]` 和 `[已处理/总任务][失败]`。
`--force` 会重算全部所选任务并更新共享文件，也会影响引用它们的批次；日常比较不要使用。
同一任务正在运行时会使用锁目录防止重复计算；进程异常退出留下的锁应在确认进程结束后清理。

主要文件：

- `experiment_manifest.json`：批次声明的全部任务、schema、共享结果路径和配置摘要；
- `failures.json`：失败任务，完整成功时为 `[]`；
- `config.json`：规范化算法配置、variant、schema 和预算；
- `metrics.json`：最终指标、FE、初始化哈希和时间分解；
- `storage_identity.json`：共享结果的标识、实现与依赖版本，以及旧结果来源；
- `history.csv`：固定 FE 检查点的收敛历史；
- `final_population.csv`：最终决策变量、目标值和可用的 provenance；
- `iemoec_diagnostics.csv`：IEMOEC 每轮预算、来源贡献、覆盖和记忆诊断；
- `lineage_audit.csv`：S4 的谱系、资格检查、组合亲本与坐标继承审计。

汇总程序默认严格验证 manifest，缺少或出现额外任务都会报错。探索性不完整结果只能显式使用
`--allow-incomplete`，并会生成排除记录。

```powershell
python scripts/summarize.py results/my_run
python scripts/plot_results.py results/my_run --kind all
```

汇总产物包括描述统计、配对 Wilcoxon、Holm 校正、Vargha–Delaney A12、Friedman 检验和图表。

离线审计不同 HV 参考点，不需要重新运行算法：

```powershell
python scripts/audit_hv.py results/my_run `
  --reference-points 1.1 1.5 2.0 `
  --samples 200000
```

## 11. 项目结构

```text
src/iemoec_experiment/
  config.py               实验配置、版本 profile 与 schema
  problems.py             DTLZ/WFG 问题工厂
  factory.py              baseline、参考方向和公共算子
  initialization.py       跨算法公共初始化
  normalization.py        目标归一化
  directions.py           方向子集和方向目标
  directional_memory.py   S3 持久方向记忆
  source_budget.py        S3 固定/自适应来源预算
  iemoec.py               S2/S3 算法核心
  principle.py            principle/S4 原理验证核心
  iemoeo.py               IE-MOEO 独立进化与变量块组合核心
  metrics.py              参考前沿与质量指标
  manifest.py             实验任务清单
  result_store.py         按算法归档、跨批次复用和历史基线导入
  runner.py               单任务执行、计时和标准输出
scripts/
  run.py                   统一批量实验入口
  summarize.py             统计检验与汇总
  plot_results.py          收敛、箱线和平行坐标图
  audit_hv.py              离线 HV 审计
  draw_iemoec_framework.py 算法框架图
tests/
  test_experiment.py       实验平台与 S2/S3 测试
  test_principle.py        principle/S4 测试
  test_iemoeo.py           IE-MOEO 机制、预算、复现与集成测试
docs/
  第二次formal实验0920.md   当前正式实验报告
  实验改进方案0912.md      S3 设计与实验方案
  原理验证版本0914.md      S4 实现边界与审计说明
```

## 12. 研究与实现边界

- 旧自实现 baseline、DTLZ/WFG、遗传算子和指标已经移除，公共组件统一复用 pymoo；
- S3-Elite 的正式优势是经验结果，不构成极值组合理论的数学证明；
- S4 的有限邻域“极值资格”不能称为严格驻点或 KKT 证书；
- 性能线同时覆盖无约束与约束、有限边界的连续多目标问题；S4 仍只支持无约束问题；
- formal 使用 `400N`，pilot 通常使用 `200N`，二者不能直接拼接 seeds；
- 修改算法行为必须提升 algorithm schema 并使用新 run name；纯等价性能优化可以保留 schema，
  但必须用固定 seed 回归确认最终种群和诊断记录不变。

下一阶段优先研究：修正精英保护后的方向占用、降低 M=3 退化、改善 DTLZ1–4 的规则前沿表现，
以及为 WFG6/9 引入对变量关联更友好的亲本选择。任何新版本都应先小规模机制验证，再使用独立 seeds
进行确认，而不是直接重跑并反复调参全部 formal。

## 13. IE-MOEO

`IEMOEO`（标签 `IE-MOEO`，当前独立 algorithm schema 3）是独立算法；schema 1/2 历史结果保持原样。
本研究线将既有 IEMOEC 作为**前期对照版本**，其结果不能归因到隔离、亲本选择或块组合中的单一机制。
新增实现不修改 IEMOEC 的版本配置、算法核心和历史结果格式。

IE-MOEO 每轮从起源者重新变异生成小群体，在各群体内部用归一化加权和竞争，
选出代表并进行邻域支配检查，再执行变量块组合、变异、修复和全局环境选择。
默认 `P=max(2, ceil(0.2N))`、小群体大小 20、局部代数 1、亲本池上限 10、组合对数上限 25。
三目标的 `N=91, P=19`，四目标的 `N=84, P=17`。

```powershell
python scripts/run.py --preset custom `
  --algorithms IEMOEO IEMOEC NSGA3 `
  --iemoec-variant s3_elite `
  --problems dtlz2 --objectives 3,4 --seeds 1 `
  --evals-per-pop 100 --workers 1 `
  --run-name smoke_iemoeo_s3 --verbose-fe
```

算法名支持大小写。`--iemoec-variant` 只选择 IEMOEC 的前期对照版本；省略时仍按原规则使用 S2。

| 参数 | 含义 |
|---|---|
| `--objective-weights 0.25 0.25 0.25 0.25` | 所有小群体共用的局部竞争及 ASF 偏好权重，默认等权；数量必须等于目标数、和为 1 |
| `--normalization-mode global` | 每轮从新建小群体的联合目标建立公共尺度，局部进化期间冻结 |
| `--normalization-mode legacy` | 局部交配/选择时从相应候选池建立尺度；跨群体亲本排序仍用本轮公共尺度 |
| `--principle-probe-radius 0.01` | 旧代表支配检查使用归一化欧氏距离；local_scalar 使用归一化 RMS 距离；0 时全部入选，两种半径不可直接混用 |
| `--parent-check-mode representative_dominance/local_scalar` | 默认保留旧代表支配规则；local_scalar 用本轮已评价局部池寻找更优标量值，不额外消耗 FE，仍不是极值证明 |
| `--parent-pool-limit 10` | 资格池按非支配等级、同级按归一化加权和选取亲本的数量上限 |
| `--combination-pairs-limit 25` | 无放回抽取不同亲本索引对的上限，每对产生一个候选后代 |
| `--block-size 4` | uniform 的块数；大于变量数时每个坐标独立成块 |
| `--block-mode uniform/known_separable/shuffled_known` | 坐标等分、位置/距离分组，或同块尺寸的随机坐标分组；shuffled_known 要求 block-size=2，使用独立随机流 |
| `--combination-method structured/random_coord/sbx_only/none` | 整块继承、逐坐标继承、SBX 或无显式全局组合；none 将名义组合 FE 转给局部搜索 |
| `--representative-selection local_best/local_random/global_best` | 每岛最佳、每岛随机或联合池标量最佳代表；后两者只用作机制对照 |
| `--iemoeo-survival nsga3/rank/rank_crowding` | 参考方向、等级加随机截断或真实 NSGA-II 拥挤距离；默认仍是 nsga3 |
| `--iemoeo-selection-audit` | 记录候选对保留、亲本池变化、组合块在变异前后的完整性与后代入选，不使用搜索随机流、不消耗 FE |
| `--no-isolation` | 局部进化的交配池改为全部小群体的联合池 |
| `--no-parent-check` | 所有小群体代表直接进入资格池 |
| `--no-block-combination` | 组合阶段改用 SBX，仍执行变异与修复 |
| `--no-diversity-maintenance` | 全局选择按等级填充，末层随机截断，不使用拥挤距离 |
| `--no-elitist-pool` | 全局候选只取资格池与组合后代 |

`--origin-ratio`、`--island-population`、`--inner-generations-early/late` 沿用公共入口；
新算法仅支持无约束连续问题，默认修复为裁剪到变量边界。
代码中的 `runner.repair(problem, X)` 可替换成后续网络问题的修复函数。
已评价决策按完整坐标缓存，重复候选不会再次计费，因此实际扩群 FE 可能小于 `P×n_g`。
预算不足时按起源者交错顺序截断评价批次；结束时对当前可用候选进行合并与选择，返回非支配前沿。
如果尚有 FE，而去重后的候选不足 P 个，当前明确报错，因为规格没有定义该边界的补足规则；
不会静默缩减起源者数或引入未规定的新解。预算已经耗尽时无需构造完整下一代，直接保留最终前沿。
连续 20 轮都没有新决策时明确报错，不通过重复评价或额外随机重启虚构预算消耗。

新增输出：

- `iemoeo_diagnostics.csv`：每轮扩群、局部进化、组合 FE；原始资格入选率、保底标记、跨群体亲本数。
- `metrics.json` 的 `evaluation_breakdown`：起源者初始化、首次扩群、后续重建、局部进化、组合；合并选择为 0 FE。
- `baseline_solution.json`：最终前沿经 min/max 归一化后，用 `max(F_normalized / max(weight, 1e-6))` 最小者得到的基线解。

资格入选率在保底补足之前计算，不把补足者记成合格极值。
两种有限样本邻域检查都只是一种筛选规则，不能证明局部最优或数学驻点。
`known_separable` 只利用标准位置/距离分块，也不声称 WFG 各块在数学上完全独立。

附件指定的秩和检验可显式运行，旧配对检验仍为默认值：

```powershell
python scripts/summarize.py results/smoke_iemoeo_s3 --target IEMOEO --test-method rank_sum
python scripts/plot_results.py results/smoke_iemoeo_s3 --kind all
```

秩和结果保存为 `wilcoxon_rank_sum_holm.csv`，胜/平/负保存为 `win_tie_loss_rank_sum.csv`。
少量 seed 的冒烟结果仅用于实现验证；正式比较和消融仍需按冻结配置完成 30 个独立 seed。

## 14. IE-MOEO pilot 分析与机制实验

原 pilot 的审计见 [pilot 分析](reports/iemoeo_pilot_200n_v1_analysis.md)，原 16 次机制冒烟的
结论及新对照说明见 [机制冒烟评估](reports/iemoeo_smoke_mechanism_assessment.md)。
原 v1/v2 方案和冻结结果保持不变。v2 的 1350 项机制 pilot 已完成：显式维护、全局组合和
每岛最佳代表有正向开发趋势；默认邻域检查没有改变实际亲本池，整块继承没有稳定优于普通组合。
当前调度器默认使用 `experiments/iemoeo_mechanisms_v3.json`。
新实现、证据边界及完整命令见 [v3 实验安排](reports/iemoeo_v3_experiment_plan.md)。

```powershell
python scripts/analyze_iemoeo_pilot.py results/iemoeo_pilot_200n_v1
python scripts/run_iemoeo_mechanisms.py --stage pilot --suite core --workers 4
```

第二条命令只登记 core 的 1440 项；加 `--execute` 实际计算。
v3 pilot 使用新开发 seeds 6–15、200N，结果在 `results/iemoeo_mechanisms_v3/pilot/<suite>`。
parents 为 900 项，blocks 为 1260 项，完整 attribution 为 3060 项；同配置锚点跨套件复用。
core 已包含隔离×组合的完整 2×2 和显式维护、代表选择的单因素控制。
正式 core 确认使用独立 seeds 31–60、400N，共 4320 项；它可以针对已冻结的原核心直接进行，
新邻域/分块候选则应先完成开发 pilot，不能在确认集上挑胜者。

```powershell
python scripts/run_iemoeo_mechanisms.py --stage pilot --suite attribution --workers 4 --execute
python scripts/summarize_iemoeo_mechanisms.py results/iemoeo_mechanisms_v3/pilot/attribution
```

汇总新增 `contrast_overview.csv` 和 `interaction_overview.csv`，分别列出数值方向与显著结果；
`=` 只表示没有检出显著差异，不表示等效。不要把分套件结果中最有利的 p 值当作完整 attribution 校正。

实验中断或个别任务失败后，按原方案只补未完成项：

```powershell
python scripts/run_iemoeo_mechanisms.py --stage pilot --suite attribution --workers 4 --retry-incomplete --execute
python scripts/summarize_iemoeo_mechanisms.py results/iemoeo_mechanisms_v3/pilot/attribution
```

`--retry-incomplete` 保留完整冻结清单，只启动不完整的机制组；其内部通过统一入口的
`--only-incomplete` 只向工作进程提交未完成任务，不重算已完成 seed，不使用 `--force`。
切换套件时，已复用组也会登记新的结果引用清单；全部命中缓存的批次同样可以完整汇总。
汇总仍要求全部结果完整；缺失时列出组名、函数、M 和 seed，并以非零状态退出。

结果库使用操作系统文件锁，进程异常退出后锁自动释放；有本协议身份的遗留锁目录可安全接管。
旁边的 `*.writer.lock` 是永久互斥文件，不要手工删除。旧版本没有身份的空 `.lock` 目录不会被
按年龄自动清理；必须先确认旧实验进程已经退出，再清理对应遗留目录，保留结果文件。
持久化与续跑修复不改变算法、预算、schema 或科学配置，原机制结果和成熟算法缓存继续复用。

schema 2 新增代表选择、真实拥挤距离和无全局组合控制。none 将每轮
`min(亲本索引对数, combination_pairs_limit, 剩余FE)` 作为名义额度，转给原交配规则的局部搜索，
不增加总 FE、不虚构缓存命中费用；完整版本的实际组合 FE 可能因重复候选而低于名义额度。
这比较的是“组合阶段与局部搜索”的资源分配策略，不宣称各阶段实际 FE 精确相同。

联合池最佳对照先对决策去重，避免重复克隆占用代表名额；诊断另外记录资格检查是否真正改变了
最终亲本池，避免把“出现拒绝”误当成机制已起作用。
新增诊断不会使用搜索随机流；旧八组的默认搜索行为进行回归核对。IE-MOEO 源码和 schema 变化后
使用新结果目录，不混入 v1/v2；公共 baseline 的配置与实现未改动，仍可复用。
S3-Elite 不是独立进化的单因素控制，单 seed 的 A12 标签不再输出为“large”，统一标记为样本不足解释。
数学极值认证、岛内并行、低复杂度阶数及网络/DRL 联合优势仍没有被这些对照证明。

## 15. S3 支撑机制与三个核心规则的归因

S3-Elite 是 IEMOEC 的实际版本，可以作为论文候选；其性能不自动证明严格极值资格和元素组合。
新增 `--iemoeo-architecture s3_attribution`（schema4）在统一支撑层中独立切换 I/P/C/M/E：
封闭局部交配、方向最佳代表、块继承、跨轮方向记忆和方向精英保护。
默认 founder 引擎与旧 schema3、S3-Elite 和成熟算法结果保持原样，已有结果继续复用。

新入口和完整说明见 [归因与创新表述路线](reports/iemoeo_s3_attribution_plan.md)。

```powershell
python scripts/run_s3_attribution.py --stage pilot --workers 4 --execute
python scripts/summarize_iemoeo_mechanisms.py results/iemoeo_s3_attribution_v1/pilot/screen
```

先运行 16 组 screen（1440 项名义任务，M3/5/8、5 seeds），再按需要扩展完整 32 因素组合及控制，
`--suite factorial` 共 37 组、3330 项，复用先前 screen。新增资格对照区分等探测成本下的资格筛选，
不使用不合格亲本兜底；没有完整数值资格时不得称为数学极值。
汇总自动生成 `factorial_effects.csv` 和 `claim_evidence.md`，记录具体规则、条件和证据边界。

完整五因素开发结果后的精简独立确认见 [下一步方案](reports/iemoeo_s3_factorial_next_step.md)。
该方案固定 SBX 候选及匹配消融，使用新 seeds61–90、相同 200N 预算，共 9 组、4860 项；
不会改动旧 screen/factorial 的冻结记录，也不会自动开始长批次。

独立确认完成后的固定研究基线为 `experiments/iemoeo_s3_frozen_v1.json`，结论与反例见
[独立确认评估](reports/iemoeo_s3_confirmation_assessment.md)。使用
`--iemoeo-frozen experiments/iemoeo_s3_frozen_v1.json` 才会运行该固定版本；原默认保持不变。
冻结入口检查参数与实现摘要，不能同时附加机制参数；它不改变同批次 S3-Elite 的配置。
