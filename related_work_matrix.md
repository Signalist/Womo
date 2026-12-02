# 稀疏读数预测核验的直接前序

主动模型比较已有固定标签预算下提高检验功效的设计，两两独立事件的尾概率也有精确界。本文将两两约束用于具有原生通道的无偏向量核验，给出完整评分协方差的保持与必要条件，并比较同协方差下的实测当期选模代价。两个来源的效果不同。[主动比较](https://proceedings.neurips.cc/paper/2012/hash/92fb0c6d1758261f10d052e6e2c1123c-Abstract.html) · [两两独立概率界](https://arxiv.org/abs/2006.00516)

独立规则的尺度优化与 Neyman 分配共享按平方根分配的数学结构。逐组可变读数预算也属于分层分配。这里的每组成本点来自局部无偏向量分差解码，两个电极的边际与解码联合优化可化为标准矩阵分式凸问题。[整数分层分配](https://www150.statcan.gc.ca/n1/pub/12-001-x/2015002/article/14249/02-eng.htm) · [矩阵分式函数](https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf)

固定原生组及同一试点二阶矩下，独立逆概率解码的目标可分离。它的精确最优值为耦合收益提供对照。本文的增量来自跨组联合选择、多预测同一批读数的约束和固定残差球上的谱保证。比较的独立规则均使用逆概率评分解码。[有界 Neyman 分配](https://www150.statcan.gc.ca/n1/pub/12-001-x/2024002/article/00003-eng.htm) · [独立对照推导](paper/icml2027/joint_decode_appendix.tex)

| 研究 | 对应的贡献边界 |
|---|---|
| Wimmer、Wu、Zhang，ICALP 2014 | 给出非自适应随机迹估计的最优方差。两维各向同性特殊情形直接相关。当前目标允许独立时序权与物理轴，并在原残差的 Frobenius 球上考虑不等奇异值。[原文](https://arxiv.org/abs/1405.7112) |
| Fitzsimons 等，UAI 2018 | 有限候选方向和最坏方差有明确前序，其查询是复二次型。[原文](https://arxiv.org/abs/1608.00117) |
| ATOMO 与 Benzing 等 | 无偏原子抽样、按奇异值抽样及 Frobenius 风险最优的低秩近似均有前序。本研究关心指定方向及最坏方向方差。双斜轴是强基线。[ATOMO](https://papers.nips.cc/paper/2018/hash/33b3214d792caf311e1f00fd22b392c5-Abstract.html) · [ICML 2019](https://proceedings.mlr.press/v97/benzing19a.html) |
| Active Testing 与目标导向实验设计 | 限标签预算选样及围绕目标函数设计观测有前序。当前的设计变量是标签的分量投影方向。[Active Testing](https://proceedings.mlr.press/v139/kossen21a.html) · [目标导向设计](https://arxiv.org/abs/1802.06517) |

## 历史研究的前序

本文考察相同测点、次数、能量下，**历史观测时序与未来命令时序的交互**。将初态对参数的解释投影掉属于经典回归与估计思想。在线部分更新、条件上下文和传感器设计都有直接前序。文献核查看到了足以排除通用算法首创性的重叠。本次增量的证据单位是两种非线性 PDE 中成对的历史与未来分支，以及估计器状态/参数互换对照。

| 前序 | 假设、训练监督及在线信息 | 实现核查和本项目差异 |
|---|---|---|
| RKN、Action-Conditional RKN | 学习观测编码与局部线性潜空间转移，用分块协方差做高维过滤，后者显式输入当前动作。目标依具体估计或动力学任务而定。 | 作者 RKN 与带动作版本代码均有公开提交。本项目沿用因果测量—预测时序，另测试同回合参数证据与未来命令。见 [RKN](https://proceedings.mlr.press/v97/becker19a.html)、[带动作论文](https://proceedings.mlr.press/v155/shaj21a.html)、[作者实现](https://github.com/ALRhub/action-conditional-rkn)。 |
| HiP-RSSM | 用支持转移集汇聚高斯任务上下文，在递归状态空间中按上下文预测，部署依赖过去的观测、动作。 | 核查 setFunctionContext.py、contextual_predict.py。独立实现 hip.py 保留高斯任务后验、动作条件预测、观测/记忆两槽及交叉协方差。适配了滚动支持、潜在块内转移、掩码场编码与全场多步监督；另有仅保留上下文编码的 context-GRU。两者均未复刻原论文机器人分数。[论文](https://arxiv.org/abs/2206.14697)、[作者代码](https://github.com/ALRhub/HiP-RSSM/tree/f4adef0ce5ed4b37c9847973df320f72965bd330)。 |
| CoDA、LEADS | 跨环境学习共享动力学和环境特异部分。CoDA 通过低维码生成权重差，迁移时从支持轨迹适配上下文；LEADS 给环境函数加结构与正则。 | 作者 CoDA 的 ode_model.py 使用线性超网络，adaptation.py 冻结共享参数。coda.py 实跑降阶线性特例，训练每段 12 步支持的标量码与执行器方向，测试时对相同稀疏支持联合优化隐状态和码。离散转移、线性生成方向与二次目标限制了比较；LEADS 独立实现未运行。[CoDA](https://proceedings.mlr.press/v162/kirchmeyer22a.html)、[作者实现](https://github.com/yuan-yin/CoDA/tree/17b73521394f2a5986e5418c32ad2965c97cd8c0)、[LEADS](https://arxiv.org/abs/2106.04546)。 |
| K-PWM | 以 Koopman 双线性潜在动力学和非线性译码器训练部分观测模型，使用滤波/平滑，评价预测和控制。 | 作者论文提供代码地址，此轮未确认可运行的固定提交，未对其性能排序。本文多步评分严格区分过滤与可看未来的平滑。[原文](https://arxiv.org/abs/2611.11521)。 |
| DyWA | 在操作任务中由观测动作历史推断物理特性，借助模拟中的教师信息与动作预测蒸馏。 | 作者代码面向非抓取操作、点云和策略训练。本文不迁移机器人策略；固定规划器仅替换估计器。[项目及论文](https://pku-epic.github.io/DyWA/)、[作者代码](https://github.com/jiangranlv/DyWA)。 |
| DiffusionPDE、SCOPE | 稀疏场反演使用生成先验或完整场教师。SCOPE 配对稀疏上下文和完整目标，支持一次前向恢复。 | 作者公开训练与推断入口，核对代码树。本文主结果针对已知动作下尚未到达的物理场，未以同时刻重建为主张，两者未作为数值比较对象。[DiffusionPDE](https://github.com/jhhuangchloe/DiffusionPDE)、[SCOPE](https://arxiv.org/abs/2609.36527)、[SCOPE 代码](https://github.com/ru1ch3n/SCOPE)。 |
| UniPDE-Bench | 部分 PDE 观测的方向可恢复性评价，局部输出几何可作为与估计器独立的参考。 | 本次另外操纵输入相位、未来命令，比较每回合的实际未来预测与控制。没有将局部秩当成全局唯一性证明。未运行原基准。[原文](https://arxiv.org/abs/2609.12493)。 |
| Observability Informed Partial-Update Schmidt Kalman Filter | 用可观测性调节需要谨慎处理的分量及其部分更新，保留交叉协方差。 | 本次有 Joseph 协方差的常数部分更新、用历史条件信息设权的部分更新和完整增广 EKF。信息权重是本实验的适配，未声称逐式复现原文两种策略。[原始会议论文](https://doi.org/10.23919/FUSION49465.2021.9626946)。 |
| 联合/双重滤波、MHE、滑窗系统辨识 | 先验、过程噪声、窗口以及状态参数互相关会影响辨识。已有 MHE 按时间变化的激励自适应正则化。 | 解析例上精确增广 KF（与线性 UKF 等价）、随机增广 EnKF、滑窗最小二乘均实跑。PDE 有联合 EKF 与线性降阶 MHE。通过白化后对状态雅可比做 Schur 补得到信息是已有技术。[非线性联合 MHE](https://arxiv.org/abs/2312.13175)、[时变参数 MHE](https://www.sciencedirect.com/science/article/abs/pii/S2405896324014320)。 |
| 周期采样辨识与目标导向设计 | 周期测试输入的可辨识性与测量时刻有关。目标导向设计将后验不确定性投射到应用量。 | 既有理论已预期采样时序和下游目标的重要性。本文的实验增量是固定空间覆盖和输入能量后的双重交互，配上独立求解器、坐标交换及真实执行代价。没有设计新的普适最优传感器。[周期输入和采样](https://www.sciencedirect.com/science/article/pii/0005109882901091)、[目标导向逆问题](https://arxiv.org/abs/1802.06517)、[用于控制的实验设计](https://doi.org/10.1007/978-1-4471-5102-9_103-1)。 |

固定作者仓库版本与文件入口见 results/author_code.json。可访问代码树只证明源码可读。本项目的运行状态以 results 各表和 runs 的已完成记录为准。

## 决策可修正性与实测电流转换

| 最接近的前序 | 已有贡献 | 本文可由数据单独检验的增量 |
|---|---|---|
| LQG 中的感知与控制联合设计 | 在传感成本或性能约束下选取传感器，并推导控制指标。 | 先固定估计器、传感器集合及规划目标，同一前缀生成四种动作修正间隔。在非线性植物上逐动作重放；逐步可修正有等效门槛，单次承诺和两次决定分别评分。[Tzoumas 等](https://arxiv.org/abs/1802.08376) |
| 间歇控制 | 估计行动间隔对控制的作用，有人体与机器实验。 | 在状态和增益均隐藏的配对回合中操纵历史观测相位，并隔离是否继续学习增益。本文沿用已有间歇控制概念。[Loram 等](https://pmc.ncbi.nlm.nih.gov/articles/PMC3405763/) |
| 电池脉冲响应的时间尺度 | 电压除以电流跃迁的估计会随采样时间和极化过程变化。 | 给两个观测方案各两次历史电压，跨过的是相同事件中的一次卸载；评价新电流开始约一秒后的预测，而非给阻抗作标定。固定时钟和带符号负载验证直接检验部署假设。[Barai 等](https://doi.org/10.1038/s41598-017-18424-5) |
| NASA 随机使用工况下的参数适应 | 原始研究在随机工况下研究电芯退化并适配电化学模型。 | 数据和激励来自该项目。这里固定预测起点和测量预算，在不同电芯、温度和电流极性上评估信息收益，按设备推断。[Bole、Kulkarni、Daigle](https://doi.org/10.36001/phmconf.2014.v6i1.2490) · [NASA 原始数据入口](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/) |
| 预测观测下的信念空间规划 | Platt 等用最大似然观测传播名义信念以规划未来动作。 | 本文在执行时向同一观测器输入其预测或实际读数，以真实动力学下的配对代价比较这次替换。[原论文](https://www.roboticsproceedings.org/rss06/p37.html) |
| 残差驱动的学习滤波 | KalmanNet 在卡尔曼估计流程中学习增益，测量残差为零时状态均值校正为零。 | 本文在同一个确定性 GRU 上仅改变零残差约束，再检验这个选择如何影响参照代价和实际读数代价。[原论文](https://doi.org/10.1109/TSP.2022.3158588) |

## 流体测量与控制归因

| 直接前序 | 已有研究可以回答什么 | 此稿实际检验 |
|---|---|---|
| [Langland & Baker 2004](https://doi.org/10.1111/j.1600-0870.2004.00056.x) | 评价同化观测对未来预报误差的影响。 | 固定现代预测器的重新计算操作，比较读数边际收益与模型最终误差的排序。 |
| [Mole 等 2026](https://doi.org/10.1038/s44172-026-00667-8) | 把风场策略的动作序列重放到独立入口条件，直接检验对反馈的依赖。 | 在相同扰动初态上给两个公开策略做配对交换，并同时估计动作匹配收益之差和使用现场探针时的代价差。动作回放已有明确前序。 |
| [RealPDEBench](https://arxiv.org/abs/2601.01829)、[The Well](https://arxiv.org/abs/2412.00568)、[HydroGym](https://doi.org/10.1038/s41586-026-10917-6) | 提供实测和数值流体预测、控制环境及经训练基线。 | 对固定发布权重做稀疏速度替换或原生闭环动作重放。结论针对指定窗口和信息干预。 |

### 稀疏选模与实测工况选择

| 原始来源 | 已有能力 | 本文实际比较的量 |
|---|---|---|
| Horvitz & Thompson (1952)；Kossen 等 (ICML 2021) | 以纳入概率校正抽样误差，或用有限标签估计模型测试风险。 | 后续帧只释放一个与刷新位置不同的随机相位，在相同传感器预算下选定模型与是否重启，再用未参与选模的实测流场比较部署误差。稀疏误差估计本身沿用既有抽样原理。[原始抽样论文](https://doi.org/10.1080/01621459.1952.10483446) · [Active Testing](https://proceedings.mlr.press/v139/kossen21a.html) |
| RealPDEBench 的翼型和受迫圆柱 | 提供条件级分割、测量速度和多种预测权重。圆柱实验公开实际施加的振动频率。 | 翼型比较锁定的稀疏选模规则。圆柱在每个频率已采集短历史之后选择工况，按对应实测横向速度平方计分，真值仅在选定后使用。[翼型](https://realpdebench.github.io/datasets/foil/) · [受迫圆柱](https://realpdebench.github.io/datasets/controlled-cylinder/) |
| HydroGym 的 Kolmogorov 实现 | 自带两种训练器、五个种子配置、平均动作和网格搜索常值基线、训练初态之外的公共评价设计。PPO 和 GPPO 同时改变了优势归一化和梯度项。 | 在提前冻结的跨雷诺数、跨训练种子对照中，精确保留互换动作词的罚项并测量流场匹配收益。常值动作从独立旧起点拟合。本文无意认领常值基线或训练配方。[作者代码与协议](https://github.com/dynamicslab/hydrogym/blob/0c063d9d98a40af0fe410ce6115dc2327dd7851c/examples/jax/kolmogorov_gppo/README.md) |
| Murphy (1993)；Elmachtoub & Grigas (2022) | 前者区分预测质量与对使用者的决策价值，后者将选定解的实际代价写成决策损失并研究训练目标。 | 受迫圆柱三种候选频率都有实测记录，能在不同评价时域比较已锁定选择的实际损失。把预测误差与决策损失区分开的概念已有明确前序。发布方预测排行榜使用原有前向指标；本文检验另一个实际可执行的校准规则。[预报质量与价值](https://journals.ametsoc.org/view/journals/wefo/8/2/1520-0434_1993_008_0281_wiagfa_2_0_co_2.xml) · [决策损失](https://doi.org/10.1287/mnsc.2020.3922) |

Renn 等在独立的圆柱尾流 PIV 上比较 U-Net、FNO、DMD 等随预报时域的能量偏差。Hou 等建立 POBench-PDE，直接从部分可观测空间场训练算子。稿件的经验问题限定为已发布模型的稀疏校准指标是否能选出后来实测损失较低的选项。物理流体上比较架构、从不完整数据学习和预报时域敏感性均已有直接前序。[实验尾流](https://doi.org/10.1063/5.0354356) · [部分观测算子](https://arxiv.org/abs/2601.15547)

Murphy（1992）对比气候平均、持续值及两者线性组合作为预报技巧分数的参照。对于同一总体和共同正分母，按误差相对持续值的技巧评分与按最终误差的排序完全一致。本文的读数收益使用每个模型自己的参照，以隔离同一模型收到数据的作用。经验贡献落在该参照如何改变留出条件上的选模与选频。[原始论文](https://journals.ametsoc.org/abstract/journals/wefo/7/4/1520-0434_1992_007_0692_cpatlc_2_0_co_2.xml)

## 固定预测系统中观测影响的实际使用

ECMWF 用含与不含 Aeolus 风速观测的预报试验支持了 2020 年 1 月 9 日业务启用这一数据源。海冰同化研究用相对于各次背景场的分析误差改善比较同步与异步同化，同时报告绝对误差。两者分别给出了观测启用决策与自参照改善指标的实际用途。主稿将把这一指标迁用于跨模型部署作为可检验的假设，证据限于已封存的候选和工况。[ECMWF 业务说明](https://www.ecmwf.int/en/about/media-centre/news/2020/ecmwf-starts-assimilating-aeolus-wind-data) · [Durán Moro 等，式 6、图 10](https://tc.copernicus.org/articles/18/1597/2024/)

## 高秩固定方向评估

Barnes、Cameron、Howard 研究给定均值与秩限制的最小 Frobenius 失真。Liu 研究随机低秩因子的矩阵乘向量行为、稳定性及方向误差。对本稿所有白噪声最优构造，其矩阵乘向量误差具有相同的整个二阶矩阵，但标量验证的最坏方差可以不同。秩三优化的完全正矩阵与双非负矩阵等价性来自 Maxfield–Minc；本稿借助这项经典结论把波束设计化成可验证的凸程序。[矩阵失真](https://arxiv.org/abs/2505.09647) · [矩阵乘向量](https://arxiv.org/abs/2611.00787) · [矩阵分解](https://doi.org/10.1017/S0013091500014681)

## 可用总数的编码

查询树的叶节点给出多项式次数界，这是既有的下界工具。本文固定一个可用坐标并改变其损失差，通过输出差分把次数从读取预算降一阶，再由总数标签内的插值约束得到最小标签数。原生通道不能逐坐标任意查询。双组原生读数的可观测支持把最小标签数改为未读坐标数加一。证明和余数构造都限于计数型元数据。[查询复杂度综述](https://doi.org/10.1016/S0304-3975(01)00144-X) · [原生证明](paper/icml2027/joint_decode_appendix.tex)

固定采样下，要求每个目标的方差均不高于完整计数估计，会迫使同一个观测掩码上可混淆的不同总数各用独立标签。这把无偏估计的方差约束连接到零错误侧信息编码。本文允许位图消息并给出发生标签混淆时的定量方差下界。前缀编码本身采用经典码树容量论证。[零错误侧信息](https://doi.org/10.1109/TIT.1976.1055607) · [本稿证明](paper/icml2027/joint_decode_appendix.tex)
