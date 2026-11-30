# 最接近的工作与可证伪的差异

截至 2026-11-30。文献结果均为作者报告。论文全文抽取和哈希见 data/manifests/sources.json，实际读取的作者实现见 data/manifests/author_code.json。本文没有独立复现下表的作者模型性能。

| 前序 | 已有能力 | 本项目检验的差异、可否定的实验和对照 |
|---|---|---|
| [TopoDiff](https://decode.mit.edu/projects/topodiff/) | 扩散生成结合柔顺度和浮岛引导。作者采样脚本有两个引导函数，训练数据包括载荷和物理通道。 | 生成会改变候选集。本项目固定四个既有拓扑，只改变挑选哪一个。真实初始柔顺度排序若没有达标收益，便削弱该排序靶标。 |
| [OAT / OpenTO](https://proceedings.neurips.cc/paper_files/paper/2025/hash/e18bc16dc2a8819e391bdfc467459295-Abstract-Conference.html) | 任意形状/分辨率的潜空间生成；作者代码同时对多样本运行 FEM，并支持后续修正。 | 复用其样例作跨实现检查。把相同候选的全部修正轨迹跑完，区分初始真值排序与后续达标排序。OAT 生成器本身没有参加数值排名。 |
| [TopoDiT / OAT2](https://huggingface.co/OpenTO/TopoDiT) | 688.6M 参数、流匹配、best-of-4 和 10 步 PGD 失败率为模型卡报告。 | 与仅预测初始合规性高度重合。冻结池内实际计费的精算筛选四个是必需对照。权重卡的 MIT 标签和代码、数据许可分别登记。 |
| [OAT3D](https://arxiv.org/html/2611.29253v1) | 稀疏边界编码，体素 VAE 和扩散生成；附录 K/L 分开评估后优化、初值、时间和迭代，另报告失效分布。 | 三维、生成暖启动和时间统计已有直接前序。本项目无三维贡献，在同一组备选轨迹上确切核算两种排序目标。 |
| [TopoEdit](https://arxiv.org/html/2602.22430v1) | warp、填充和禁设区在潜空间修改，部分加噪与后续 SIMP 恢复。 | 本实验改动为将均匀场替换为经体积校正的历史初值；没有交互编辑或禁设区外推。 |
| [DINO](https://arxiv.org/pdf/2206.10745)、[MR-DINO](https://arxiv.org/abs/2305.20053) | 低维投影雅可比监督；后者面向含不确定参数及控制的风险优化，作者实现包含二维流动控制训练和数据生成。 | 小型 Hermite 核在相同候选上单方向导数监督，普通前向与显式变化场共用输入维度和核。直接比较真实达标，不能把该基线当 DINO 作者复现。 |
| [Cheng 等，ICML 2025](https://proceedings.mlr.press/v267/cheng25f.html)、[切向一致性训练](https://arxiv.org/html/2609.32797v1) | 前者使用优化轨迹、Virtual-Fourier 层及混合精算；后者从灵敏度方程和随机切向方向构造在线损失，讨论算子条件数。 | 导数监督和精算回退均已有。这里付费一次回代产生切向标签，用同数据的普通前向、标量和独立复核的收益作检验。没有实现以上网络或声称优于它们。 |
| [SOLO](https://www.nature.com/articles/s41467-021-27713-7) | 标量目标代理在优化中围绕当前解采样并反复用 FEM 更新。 | 固定初值仅做一次选择，在线数据采集会改变决策过程。同预算直接标量回归是对照，沿途代理替换不在否证范围。 |
| [CinDM](https://arxiv.org/html/2401.13171)、[DiffuMeta](https://doi.org/10.1038/s42256-026-01218-8) | 前者组合生成能量做设计，后者在壳材料中用代数几何表示结合目标力学响应。 | 都有条件响应与多解设计。这里不用材料数据、代数生成或组合能量。应在同物理与同候选协议下测试才有性能可比性。 |
| [When is it Actually Worth Learning Inverse Design?](https://www.research-collection.ethz.ch/server/api/core/bitstreams/6dcc4b50-68cb-424d-9cb1-bf568fb78258/content)、[作者更早的热设计研究](https://ideal.umd.edu/assets/pdfs/2022_shai_inverse_heat_conduction_IDTEC.pdf) | 已比较最近邻及学习初值、修正轨迹和完整经济性，讨论初始目标与后续迭代的差异。 | 这里给出的新增实证是逐题穷举同四个候选的后续轨迹，报告准确初始排序、实际收费、事后最快三个量，及独立弹性验证。摊销账和“初值影响收敛”均非新机制。 |
| [Top88 / Top99neo](https://www.topopt.mek.dtu.dk/apps-and-software/new-99-line-topology-optimization-code-written-in-matlab)、[ROM 信赖域](https://arxiv.org/abs/2004.05756)、[回收预条件器](https://github.com/odedamir/topopt-mgcg-matlab)、[多载荷压缩](https://arxiv.org/abs/2103.04594) | OC、密度过滤和高效装配，利用已得状态建降阶模型，重用预条件器，或压缩载荷右端项，都能减少计算。 | 这里作单载荷直接稀疏分解，预分配装配、柔顺度伴随复用当前位移、切向复用 LU。开发集跑延续、双随机起点、检索与粗到细；固定候选排序另跑粗网格前向。没有大规模迭代求解器或 MMA 的优势主张。 |
| [TopOpt benchmark 作者代码](https://github.com/Tryphon-hub/topopt-benchmark)、[2026 神经初值元学习](https://www.sciencedirect.com/science/article/pii/S0952197626020476) | 已有按最近历史边界条件重启、计 FEM 次数的实现，以及专门学快速适配初值的研究。 | 不以“把最近邻放入拓扑优化”作为贡献。直接预测后续修正次数只有胜过最近邻并过成本门槛才值得推进。 |

保留一个主假设和一个备选。初始排序与达标步骤的脱节由真实反馈检验。只在后续收益成立时才有理由继续跨目标、跨几何或扩展模型。本项目没有达到可单列为新算法的证据门槛。

## 有限目录验收的新增对照

| 最近前序 | 可检验的差异 | 结果与边界 |
|---|---|---|
| Peeters 等的保守近似、Hoang 等的双场降阶，Huynh 等的逐次约束 | 双方获知全部材料扰动并允许跨情形推断。比较仅返回标量与返回元素能量时的查询成本 | 动态标量下界在隐藏参与系数与目录探针限制下成立。已知内部参数或开放分组探针会改变结论；有限元上实际运行了两种标量传播对照。 |
| Sui 与 Tang 的事后最短决策证书，Rockafellar 与 Uryasev 的正部表示 | 查询之前，为所有潜在回答求最短固定列表以控制尾部区间宽度；也可由当前门槛得到无裕量查询数上界 | 固定列表与子集穷举吻合，额外规划开销在完整设计中未获回报。 |

[分离证明及最短列表](equilibrium/submission/manuscript.pdf) · [最近前序与逐项统计](equilibrium/refinement/REPORT.md)

## 只返回区域能量总和

在经典位移与互补能界上，推导只知道各区能量份额时可达的上下端点；在并联弹簧模型上，得到给定区域份额后的精确追加标量查询数。同一 FE 输入和查询前缀上比较一个总量、嵌套区域、相同数量的打乱区域及逐元素反馈；完整设计中另与可直接使用装配矩阵的共享预条件器比较。四区域弹簧构造不能预测实际 FE 目录所需的分辨率。[证明与控制实验](equilibrium/resolution/REPORT.md)

## 求解前选择

射影距离、图着色、经典能量上下界以及固定目标的矩阵向量收缩均属已知数学工具。这里给出正材料列之间的射影距离对两个证书端点的精确最坏损失解释。它决定了允许未知未来块密度变化时给定容差的最少区域和数，可用半容量最优性穷举否定；用固定横对、逐元素、封闭目录双收缩和始终最短无损记录作对照。受限链路和未限速结果分别报告。普遍运行时间收益没有证据。[原论文定义](https://proceedings.mlr.press/v221/nielsen23a.html) · [定理与实测](equilibrium/preflight/REPORT.md)

## 真实材料和流体 · 2026-11-30

固定下游窗口的雷诺剪切、横向动能与体平均热通量均有简单充分统计量。它们检验输出反馈机制在已知目标的实际价值，不能作为新的湍流理论。近期对照为预存完整场、区域均值乘积、保留交叉矩及求解端直接判定。跨时段与独立数值诊断能揭示精确归约在任务泛化和求解成本方面的边界。[逐工况检验](equilibrium/fieldstudy/fluid/REPORT.md)
