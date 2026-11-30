# 实测材料、实测流场与原生求解服务

**流体结果优先见[圆柱尾流、振动控制和热对流报告](fluid/REPORT.md)。** 两类水槽实验分别检验监测位置和实际施加的振动频率；Boussinesq 方程检验驱动设计。三个实验共同支持按下游物理量返回必要统计量。加速已采数据的评估与加速从头求解是两种不同的成本结论。另用四个公开三维扫描和一个双相钢相图验证原理的适用范围。数据均实际下载或从归档实读。[冻结协议](protocol.md) · [外部参照协议](external_protocol.md) · [逐项统计与区间](statistics.json)

## 三维图像原生物理

| 材料与场景 | 实际观测与参照 | 验证中采用的物理假设 |
|---|---|---|
| NASA PuMA FiberForm 微结构导热 | 200³ 体素，1.3 μm。原作者给出灰阶阈值 90，另一研究报告厂家室温标称上限 0.21 W/(m K)，其轴向计算值 0.203 | 空气和纤维取 0.026、12 W/(m K)，各向同性，无辐射。阈值用于和公开量级比较。[PuMA](https://puma-nasa.readthedocs.io/en/v3.1.0/puma_tutorial.html) · [Panerai 等，式 4](https://ntrs.nasa.gov/api/citations/20190000972/downloads/20190000972.pdf) |
| 压延 NMC532 正极，穿厚度离子传输 | 1-CAL 原生堆栈 320×600×604，0.398 μm。配方孔隙率 0.368、实测曲折因子 2.92–3.06 | 归一化开相传输系数 1，活性材料 0。扫描不能区分孔和碳粘结剂；以 0.368/2.99 为外部参照。[电极库](https://www.nlr.gov/transportation/battery-microstructure-library-data) · [实验表 III](https://doi.org/10.1149/2.0731814jes) |
| 压延石墨负极，穿厚度离子传输 | 5-CAL 原生堆栈 961×248×251，0.126 μm。配方孔隙率 0.388、实测曲折因子 5.40–5.54 | 相同的二相图像假设；以 0.388/5.47 为外部参照。该试样实验曲折因子只有一次测试。[电极库](https://www.nlr.gov/transportation/battery-microstructure-library-data) · [实验表 III](https://doi.org/10.1149/2.0731814jes) |
| Berea 饱和砂岩，岩石电阻率地层因子 | 400³，5.345 μm。空隙标签为 0；全图孔隙率 19.645%，数据源报告 19.6%；发布方原生 z 向图像计算 FF=25.22 | 盐水导电设为 1、骨架为 0，外部参照 1/25.22。这是电传输，不等同于渗透率或 Navier–Stokes 流动。[原始数据、CC BY 4.0](https://doi.org/10.6084/m9.figshare.1153794.v2) |

原生相邻体素采用调和面系数。两端面等势、侧面绝热/绝缘；根据单位势差的耗散推断有效输运系数。最小势能给出上界，可行单位流的耗散倒数给出下界。小数值残差由导通图上的树流修正；目标中有零导通边承载源流时，下界退回零。允许真实断路；跨样本上界可以使用任一满足电势边界的势场。每个查询的真值由独立编写的体素通量差分求解；均匀、串联、跨样本和断路由单独测试核对。金属/空气等相的系数假设及窗尺寸都会影响物理真值。[主求解与证书](transport.py) · [独立离散装配路径](voxel_reference.py)

每个场景使用 4 个先导位置和 24 个留出位置，同一位置含相邻、不重叠的 8 个 20³ 原生子体积。同一扫描的多个子区不代表多个独立材料样品。隔热场景取最易漏热两块的平均导热系数，要求不超过阈值；其余场景要求最不易导通两块的均值达到阈值。下表用外部参照值；原先导门槛的逐题结果另存。同一批样本还真正重启三候选筛选，遇到第一处合格位置就停止。[独立物理真值](audit.json) · [外部阈值下的逐位置和停止记录](published/) · [先导阈值结果](runs/)

| 场景 | 合格位置 / 24 | 三选一成功 / 8 | 全场 ms | 紧凑 ms | 服务端同规则 ms | 服务端逐一筛选 ms |
|---|---:|---:|---:|---:|---:|---:|
| FiberForm | 7 | 5 | 29.08 | 28.34 | 28.09 | 27.38 |
| NMC 正极 | 5 | 4 | 40.17 | 39.39 | 39.78 | 38.25 |
| 石墨负极 | 2 | 2 | 30.31 | 29.36 | 29.12 | 28.89 |
| Berea | 1 | 1 | 8.77 | 8.15 | 22.32 | 14.74 |

各实现均复现独立求解的合格判定。封闭目录的紧凑格式每次解返回 16 个上下界数；全场对照返回较短的节点势，不重复发送每条边的能量。考虑实际吞吐的时间选择器保留全场。外部参照下，主动请求紧凑记录相对全场的平均用时节省及条件 95% 区间依次为 **2.5% [1.4,3.9]、2.0% [−0.8,3.9]、3.1% [2.5,4.3]、7.1% [4.2,13.2]**。这些区间仅在一份扫描内以位置配对重采样 5,000 次，不能表达厂商或设备之间的变化。砂岩服务端仅返回 6 字节，但少数任务的长延迟使 22.32 ms 的均值非常不稳，计时不能仅按载荷字节估算。[完整计时和分解](statistics.json)

## 空间尺度的物理检查

| 轴向有效系数 | 192 个 20³ 子体积均值 | 24 个 40³ 父体积均值 | 原生中心 64³ | 32×32 横截面、贯穿整个扫描厚度 |
|---|---:|---:|---:|---:|
| FiberForm（W/(m K)） | 1.069 | 0.667 | 0.274 | 0.0452 |
| NMC（相对开相） | 0.281 | 0.261 | 0.220 | 0.226 |
| 石墨（相对开相） | 0.141 | 0.103 | 0.214 | 0 |
| Berea（相对盐水） | 0.0830 | 0.0595 | 0.109 | 0 |

两根完全不导通的细柱是原生掩码的真实数值结果；它们不能代表整个试样不导通。扫描裁剪、侧面绝缘和电极碳粘结剂不可分辨，都会影响和实验的比较。公开阈值在本研究中用于场景参照；认证对象是已声明离散模型的小区域，独立数值一致性不构成整件实验验收。[尺寸复验](scale.json) · [预先指定的尺寸和边界](scale_protocol.md)

## 双相钢，原有弹性逆向设计

Jarle Hjelen 的 100×117 原生 EBSD 相图，像素步长 1.5 μm，解析得到 5,657 个奥氏体和 6,043 个铁素体像素，与发布方一致。相模量取自另一试样的纳米压痕测量，分别为 225.4 和 248.3 GPa。固定泊松比 0.3，忽略晶体取向。载荷、夹持与密度优化约束由本研究设定。本次验证没有同一试样的实测载荷–位移曲线。[相图与 CC BY 4.0 来源](https://orix.readthedocs.io/en/latest/reference/generated/orix.data.sdss_ferrite_austenite.html) · [压痕实验表 1](https://doi.org/10.1038/s41598-018-24589-4)

将真实相分布接入原平面应力 FE、SIMP 滤波和 Galerkin 提案器。四个 16×8 原生窗口构成每一材料目录，16 个不同目录独立以 scikit-fem 核查所有 6 个迭代检查点。要求体积分数 0.43 并把柔顺度降到均匀初态的 70% 或 45%。首先冻结的四端口连通性要求下 **0/16** 通过；这些任务实际只在一个端口施加载荷。保留全部原始失败后，一次事后诊断对齐了载荷与连通性要求，阈值和问题保持一致，此时 **16/16** 通过。三种部署逐题返回同一密度、相同步骤和相同的付费成员次序。区域无损格式平均从 128 个能量数降至 52.81，完整设计均时却从 10.27 增到 10.80 ms；服务端验收为 10.14 ms。每个策略均平均使用 2.875 次细求解；此处压缩在本机属于负结果。[四端口原始记录](steel.json) · [单加载端口对照](steel_loaded.json) · [诊断登记](port_protocol.md)

## 复验和成本归属

在 womo-inverse 仓库根目录运行。所有正式网络计时使用真实的独立客户端与服务进程、同节点回环 TCP，没有软件节流。四个微观材料的外部参照实验实测有效吞吐约 4.11 GB/s，空包往返约 0.021 ms。读入扫描与启动工作进程另花 3.26 s 和 3.83 s，在线指标适用于已加载服务。冷启动下单次请求不能沿用热缓存时间。双向请求、候选上传、回复和 CPU 都有记录，数值审计与文献参照分别计量。不含外部扫描采集成本、真实 WAN 或在线工厂测试。在本次环境中平台授权状态过期，没有经过验证的第二个计算节点。[服务记录](published/environment.json) · [运行环境与成本](ledger.json)

```bash
source equilibrium/env.sh
python equilibrium/fieldstudy/fetch.py
sha256sum --quiet -c equilibrium/fieldstudy/checksums.sha256
python equilibrium/fieldstudy/sanity.py
python equilibrium/fieldstudy/verify.py
python equilibrium/fieldstudy/analyze.py | cmp - equilibrium/fieldstudy/statistics.json
```

完整重测建议在独立检出中执行；计时原件会被新测量更新。有断点功能的 audit.json 和 runs 子表需使用新输出位置或干净检出重新生成。数据原件只放项目缓存，明确的第三方授权保存在来源说明中。[源文件与哈希](sources.json) · [来源与权利](provenance.md)

```bash
source equilibrium/env.sh
python equilibrium/fieldstudy/pilot.py
python equilibrium/fieldstudy/audit.py --output .tmp/fieldstudy-replay/audit.json
python equilibrium/fieldstudy/service_cases.py --reference .tmp/fieldstudy-replay/audit.json --output .tmp/fieldstudy-replay/runs
python equilibrium/fieldstudy/service_cases.py --published --reference .tmp/fieldstudy-replay/audit.json --output .tmp/fieldstudy-replay/published
python equilibrium/fieldstudy/steel.py --dev --output .tmp/fieldstudy-replay/steel_dev.json
python equilibrium/fieldstudy/steel.py --output .tmp/fieldstudy-replay/steel.json
python equilibrium/fieldstudy/steel.py --loaded-only --output .tmp/fieldstudy-replay/steel_loaded.json
python equilibrium/fieldstudy/scale.py
```
