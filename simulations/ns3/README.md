# IE-MOEO 网络仿真入门

当前阶段：新增了 ns-3.45 的 C++ 拓扑示例与实施方案。当前电脑未安装 WSL/ns-3，
因此此示例尚未编译运行，不能视为已经验证的仿真平台或算法接入。
不修改冻结的优化器实现及已有 17280 项任务配置，不自动安装系统组件或重启电脑。

## 研究流程

17280 项标准函数实验与网络仿真回答不同的问题：前者比较优化器，后者检验网络模型中的业务收益。
可以提前准备拓扑；正式应用比较前，先分析全量结果，再固定网络问题、编码、预算和算法版本。
第一步先建立纯网络、固定路由的可观测基线；第二步接入同一网络优化模型下的各优化器；
第三步再加入算力处理与动态重调度；第四步才引入 DRL，避免同时改变多个模块。

## 安装（Windows + WSL2 + Ubuntu）

以固定 ns-3.45 为入门版本，不表示它是最新版本。后续实验记录确切 tag/commit、编译器与构建参数。
若全量实验正在运行，不要为安装 WSL 重启电脑，也不要同时启动大型编译。

管理员 PowerShell 执行；若发行版名称不可用，先用 `wsl --list --online` 查看列表：

```powershell
wsl --install -d Ubuntu-24.04
```

按提示在合适时间重启、首次启动 Ubuntu，并创建 Linux 用户。
下面所有命令都在 **Ubuntu 终端** 执行，不是在 Windows 的 `(moo)` PowerShell 中：

```bash
sudo apt update
sudo apt install -y build-essential python3 cmake ninja-build git
mkdir -p ~/simulators
cd ~/simulators
git clone --depth 1 --branch ns-3.45 https://gitlab.com/nsnam/ns-3-dev.git ns-3.45
cd ns-3.45
./ns3 configure --enable-examples --enable-tests
./ns3 build -j 2
./ns3 run first
```

在 Linux 用户目录构建，避免把整个 ns-3 源码和编译产物加入算法仓库。
构建与运行使用普通用户；仅安装系统软件使用 sudo。
示例先使用默认构建配置；正式测运行时间时，统一构建选项和机器资源占用。
当前入门方案不依赖 Python bindings、NetAnim、GPU 或 ns3-gym。

## 拓扑

`metro-starter.cc` 有 12 个节点、14 条双向点对点链路，全部安装 IPv4：

- 接入 A0–A3（节点 0–3），分别连接 M0–M3。
- 城域汇聚 M0–M3（节点 4–7）组成环。
- 骨干 B0–B3（节点 8–11）组成环。
- M0–B0、M2–B2 为两条城域—骨干互联链路。
- A0/A2 向 B2 发流，A1/A3 向 B3 发流；B2/B3 目前只是业务接收端，没有计算服务队列。

| 链路 | 双向各自容量 | 单向传播时延 |
|---|---:|---:|
| 接入—汇聚 | 20 Mbps | 1 ms |
| 汇聚环 | 20 Mbps | 2 ms |
| 城域—骨干互联 | 10 Mbps | 5 ms |
| 骨干环 | 30 Mbps | 5 ms |

这些是用于制造可观察瓶颈的小规模合成参数，不代表真实运营网络标定值。
PointToPoint 链路提供每方向的队列和发送容量，不能把双向容量混加为同一约束。
默认使用各接口相同度量下的全局最短路，不模拟真实 OSPF 控制报文、控制器开销或优化器路径分流。

## 运行拓扑示例

仍在 Ubuntu 的 `~/simulators/ns-3.45` 目录：

```bash
cp /mnt/d/develop/PythonStudy/GeneticAlgorithmCode/simulations/ns3/metro-starter.cc scratch/
mkdir -p outputs/metro-smoke
./ns3 run "scratch/metro-starter --offeredMbps=2 --seed=1 --run=1 --output=outputs/metro-smoke/low"
./ns3 run "scratch/metro-starter --offeredMbps=8 --seed=1 --run=1 --output=outputs/metro-smoke/high"
```

`offeredMbps` 是每条流的应用载荷速率，共四条流；IP/UDP 开销另外占带宽。
默认仿真在 1–11 秒发流，开始时间额外随机偏移 0–0.2 秒，停止发流后保留 3 秒排空网络。
这个小例子只随机化起始相位，不等于覆盖真实业务的随机性；正式实验另需业务矩阵、突发过程和独立 trace。
`seed/run` 仅控制 ns-3 的随机性，与优化器种子分开记录。

每次输出：

| 文件 | 内容与限制 |
|---|---|
| `*-links.csv` | 固定拓扑、带宽、传播时延和子网 |
| `*-flows.csv` | 每条流 IP 包收发数、未收包数、平均时延、平均抖动、名义窗口归一化接收 IP 速率 |
| `*-flowmon.xml` | FlowMonitor 的流级计数及直方图 |

`rx_ip_mbps_nominal_window` 用收到的 IP 字节数除以名义 duration，包含清空阶段收到的包，
不是应用层 goodput，也不是精确首尾接收区间吞吐量。
无接收包的时延为空；不能记成 0 ms。
`unreceived_packets=tx-rx` 仍可能包含尚未排空的包。排空时间应通过增加 cleanup 后结果稳定来核对，
不能直接把 FlowMonitor 的超时 lostPackets 或 tx-rx 当成队列真实丢包计数。
链路利用率与队列占用需要另接各设备/队列 Trace；本示例还没有这些测量。
精确逐包 P95/P99、业务 SLA、算力服务时间也尚未实现。

先验证低负载四条流都可达、有接收、无明显未收包；提高负载后查看瓶颈时延/未收包是否变化。
固定同一 seed/run 重跑应得到一致的包级统计；输出前缀不同以避免覆盖。
以上是建议执行的验收步骤，当前尚未运行。

## 接入优化器前必须明确的接口

第一版建议用路径分配变量 x[r,p]：每个需求 r 预生成 K 条无环候选路径，
各路径的比例非负、和为 1。所有算法使用同样的候选路径、初始输入、解码修复和目标评价。
流量守恒与容量等作为约束单独处理；约束问题需要显式扩展现有标准函数工厂，
不能将当前无约束冻结配置直接宣称为已验证的约束优化器。

推荐接口：

```text
拓扑/链路容量/业务需求/候选路径/独立训练场景
                    ↓
共享网络目标评价与约束模块
                    ↓
IEMOEO、S3-Elite、NSGA2/3、RVEA、AGE-MOEA2-Stable
                    ↓
各算法 Pareto 解集 → 统一且预先固定的可行解选择规则
                    ↓
可执行的逐流路径/分流计划 → ns-3 在保留业务轨迹上验证
                    ↓
业务 goodput、时延、SLA、丢包、链路/队列统计、调度耗时
```

若优化评价使用流体近似，只能称为模型优化、包级留出验证，需报告两者偏差。
若每次 FE 都调用 ns-3，先做成本测量；不要把标准函数的 400N FE 机械套用到昂贵仿真评价。
训练/优化所用的随机场景与最终验证场景分开；各算法在同一验证 trace 上配对比较。
Pareto 解的选择规则必须一致，不能为各算法事后分别挑一个最有利的解。

**下一跳路由表不自动支持按业务任意路径比例分配。**
第一阶段可以每个业务选择单条候选路径，并实现能区分业务的转发方式；
分流阶段需要应用子流、隧道/标签或自定义转发，并验证没有环路、比例正确且任务顺序不受破坏。
普通按目的地址的静态路由只能表示下一跳兼容的方案，不能冒充任意多商品流调度。
当前 C++ 示例仅有最短路，不读取任何优化器计划。

网络第一版可先研究最大链路利用率、业务端到端时延与未满足需求等目标；
链路平均时延不能代替业务端到端时延。SLA 针对业务或请求，不是达标链路比例。
若仍以原研究方案的四目标为目标，必须新增算力任务到达、CPU 服务率、处理队列及其测量，
不能把接收端或链路带宽标为“算力利用率”。

DRL 接口在上述环节完成后再接入。先明确智能体是路由器还是链路；
连续比例动作应选择适配的算法或明确离散化，普通 DQN 不能直接输出任意连续比例。
动态控制需报告控制周期、计算延迟、旧方案保持和故障恢复时间；
离散事件仿真中 Python 求解花费的墙钟时间不会自动变成模拟网络中的控制延迟。

## 建议分批实验

| 阶段 | 拓扑/业务 | 对照与目的 |
|---|---|---|
| 连通性冒烟 | 当前 12 节点、4 UDP 流、两档负载 | 固定最短路，核对路由与指标 |
| 调度接入 | 小拓扑、固定业务矩阵 | 最短路、明确实现的 ECMP、各优化器共享模型，先验证解码与可执行性 |
| 应用 pilot | 多档负载、突发与故障、少量独立 trace | 检查性能趋势、不可行率、计算成本；冻结目标和场景 |
| 应用确认 | 保留的新 trace 与拓扑，适当的独立重复 | 配对报告正面/负面结果；控制相同 FE 与相同调度时限分别比较 |
| 协同调度 | 计算节点队列与 DRL | 传统路由、仅全局、仅局部、全局+局部，拆分协同贡献 |

## 官方参考

- [Windows 安装 WSL](https://learn.microsoft.com/en-us/windows/wsl/install)
- [ns-3.45 安装与构建](https://www2.nsnam.org/docs/release/3.45/installation/singlehtml/index.html)
- [ns-3 拓扑教程](https://www2.nsnam.org/docs/release/3.45/tutorial/singlehtml/index.html)
- [全局路由及 ECMP 的实际语义](https://www2.nsnam.org/docs/release/3.44/models/html/routing-overview.html)
- [FlowMonitor 指标及排空问题](https://www2.nsnam.org/docs/models/html/flow-monitor.html)
