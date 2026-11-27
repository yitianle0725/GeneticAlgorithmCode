# S3-Elite 与冻结版 IEMOEO 框架流程图

对应当前全量实验的两个自研版本：`IEMOEC --iemoec-variant s3_elite` 与
`IEMOEO --iemoeo-frozen experiments/iemoeo_s3_frozen_v1.json`。
第二张图是冻结候选 f11011（`architecture=s3_attribution`），不对应默认的旧 `founder` 版本。
图中 N 为公共种群规模，M 为目标数，FE 为新增函数评价次数；初始化也计入总 FE。
每批预算受剩余总 FE 截断，比例是名义分配，不包括初始化。

## 图一：S3-Elite——持久方向记忆与三来源繁殖

```mermaid
flowchart TD
    S0([开始]) --> S1["输入目标函数、变量边界、N、总FE与随机种子"]
    S1 --> S2["生成并评价公共初始种群 N<br/>建立 2M 个轴向/随机搜索方向"]
    S2 --> S3["初始化持久方向记忆与起源者池"]
    S3 --> S4{"还有剩余评价预算？"}
    S4 -- 否 --> S15(["返回最终种群 N<br/>提取非支配解集用于分析"])
    S4 -- 是 --> S5["固定本轮公共归一化尺度<br/>读取方向记忆池、联合池与方向最佳代表"]
    S5 --> S6["分配本轮新增评价预算 B≈N<br/>隔离50% / 共享25% / 组合25%"]
    S6 --> S7["局部隔离来源：50%<br/>各方向记忆池内部交配<br/>SBX＋多项式变异"]
    S6 --> S8["共享搜索来源：25%<br/>联合记忆池交配<br/>SBX＋多项式变异"]
    S6 --> S9["代表组合来源：25%<br/>本轮开始时的方向最佳代表<br/>优先匹配较远方向，SBX＋变异"]
    S7 --> S10["合并旧种群、起源者、方向记忆<br/>及三类后代"]
    S8 --> S10
    S9 --> S10
    S10 --> S11["按决策去重<br/>重建环境选择的归一化尺度"]
    S11 --> S12["从前两非支配层预留方向精英<br/>NSGA3补足，严格保留N个体"]
    S12 --> S13["使用全部去重候选更新持久方向记忆<br/>兼顾方向标量质量与决策差异"]
    S13 --> S14["更新起源者池<br/>记录本轮FE与来源诊断"]
    S14 --> S4
    classDef isolation fill:#e8f1ff,stroke:#2563eb,color:#111827;
    classDef combination fill:#fff2df,stroke:#d97706,color:#111827;
    classDef support fill:#f0eaff,stroke:#7c3aed,color:#111827;
    class S7 isolation;
    class S9 combination;
    class S3,S12,S13 support;
```

三条分支表示本轮三类后代来源，不表示代码已经将它们并行执行。
组合代表取自本轮开始时的记忆，不是先完成本轮隔离进化再选出的新代表。
方向记忆会从共同候选更新，因此不表示不同岛永不交换信息。
S3-Elite 使用固定来源份额，不启用自适应来源预算。

## 图二：冻结版 IEMOEO——局部隔离、方向优选代表与跨方向重组

```mermaid
flowchart TD
    I0([开始]) --> I1["输入目标函数、变量边界、N、总FE与随机种子<br/>加载f11011冻结参数"]
    I1 --> I2["生成并评价公共初始种群 N<br/>建立 2M 个轴向/随机搜索方向"]
    I2 --> I3{"还有剩余评价预算？"}
    I3 -- 否 --> I16(["返回最终种群 N<br/>提取非支配解集用于分析"])
    I3 -- 是 --> I4["固定本批公共归一化尺度<br/>首次初始化方向记忆，后续读取持久记忆池"]
    I4 --> I5["分配本批新增评价预算 B≈4N<br/>局部75% / 组合25%"]
    I5 --> I6["① 阶段内局部隔离进化<br/>三个同步子步：本方向池内SBX＋变异<br/>按方向Tchebycheff值择优保留"]
    I6 --> I7["② 亲本代表选择<br/>从演化后的各方向池选标量值最佳代表<br/>固定轮转槽位，最多10个代表参与组合"]
    I7 --> I8{"存在决策不同的代表对？"}
    I8 -- 是 --> I9["③ 跨方向代表组合<br/>随机抽取代表对<br/>SBX＋多项式变异，使用名义25%预算"]
    I8 -- 否 --> I10["将未使用的组合配额<br/>转回相同隔离规则的局部搜索"]
    I9 --> I11["合并旧种群、批初记忆、局部池<br/>全部局部后代与组合后代"]
    I10 --> I11
    I11 --> I12["按决策去重<br/>重建环境选择的归一化尺度"]
    I12 --> I13["从前两非支配层预留方向精英<br/>NSGA3补足，严格保留N个体"]
    I13 --> I14["使用全部去重候选更新持久方向记忆"]
    I14 --> I15["核对本批新增FE与种群容量<br/>记录诊断，进入下一批"]
    I15 --> I3
    classDef isolation fill:#e8f1ff,stroke:#2563eb,color:#111827;
    classDef selection fill:#e5f7ec,stroke:#15803d,color:#111827;
    classDef combination fill:#fff2df,stroke:#d97706,color:#111827;
    classDef support fill:#f0eaff,stroke:#7c3aed,color:#111827;
    class I6 isolation;
    class I7 selection;
    class I9 combination;
    class I4,I13,I14 support;
```

若批尾等原因留下额度，代码也会将剩余额度转回局部搜索；最后一批可能因预算截断而少于4N。
方向池的副本独立演化，但批间通过共同候选、记忆更新和环境选择发生信息交换。
这里的“最佳代表”指有限候选池中方向标量值最佳，未进行数学局部极值认证。
该冻结版关闭旧亲本资格检查与有限探测资格筛选，使用SBX，不采用整块继承。
`block_combination=true` 是通用配置字段；实际组合算子由 `combination_method=sbx_only` 决定。

## 两图的核心差别

| 环节 | 历史 S3-Elite | 冻结版 IEMOEO f11011 |
|---|---|---|
| 本轮新评价预算 | 约N | 约4N |
| 后代组织 | 隔离、共享、代表组合三来源 | 局部隔离搜索后，再选代表并组合 |
| 局部搜索 | 从记忆池产生方向内后代 | 三个同步子步，子步后按本方向标量值更新池 |
| 代表来源 | 本轮开始时的记忆池 | 本批局部演化完成后的方向池 |
| 配对 | 默认优先较远方向权重 | 随机抽取方向代表对，排除相同决策对 |
| 单独共享搜索支路 | 有，25% | 无 |
| 组合预算 | 25% | 名义25%；不可组合时转回局部搜索 |
| 支撑层 | 持久方向记忆、方向保护、NSGA3 | 保留上述支撑层 |

图二中的①②③是当前可进行条件性贡献表述的规则。图中出现一个模块只表示实际执行了该模块，
不表示它已被证明普遍有益。机制证据与反例见
[机制与创新评估](iemoeo_mechanism_innovation_assessment.md)。

旧研究文稿中“P≈0.2N个起源者→每轮重新扩展岛→邻域检查→整块继承”的流程属于 founder 版本。
若论文采用本次冻结版本，需要同步更新方法描述，不能将旧版过程和本图参数混写。

## 源码对应

- [S3-Elite 主循环](../src/iemoec_experiment/iemoec.py)：`_run_s3`。
- [冻结版主循环](../src/iemoec_experiment/iemoeo_attribution.py)：`AttributionRunner.run`。
- [方向记忆](../src/iemoec_experiment/directional_memory.py)：`DirectionalMemory`。
- [冻结参数](../experiments/iemoeo_s3_frozen_v1.json)。
