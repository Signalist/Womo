# 稀疏读数预测核验的直接前序

降低维度的回归和预测残差的量化均有经典前序。本研究固定已发布的设计无偏审计字段，证明保留任意后续附加成本下选模所需的最小线性维度，并由已接收的量化码和选模间隔验证单次选择。实测同时纳入比完整审计帧更小的精确原始整数对照。[降秩回归](https://doi.org/10.1016/0047-259X(75)90042-1) · [差分量化](https://patents.google.com/patent/US2605361)

线性变换后分别量化并分配比特是标准变换编码。这里对固定审计字段遗漏的两维预测分差，比较针对接收端任意附加成本的最坏超额代价和平方半径。三模型分差几何限定了这两种分配准则在盒内的差距。同预算强对照在实测中与最坏代价优化接近。[变换编码](https://web.stanford.edu/class/ee398a/handouts/papers/Goyal%20-%20Transform%20Coding.pdf) · [冻结对照](configs/icml/native_margin.md)

预测模型的条件轮换使用当前信息判断未来哪个预测更好。这里额外固定单组与两组抽样概率，比较相同早期评分协方差下的后续选择，并刻画早期审计分差何时能完整保留直接线性预测的信息。[预测模型条件轮换](https://doi.org/10.1016/j.jeconom.2021.10.006)

有限来源的最坏损失优化已有直接前序。这里先扣除独立抽样的逐来源风险，再将成本投影到保持两两概率的可行方向，建立凸包距离与共同严格收益的精确等价。两组留出结果检验该保证的外推边界。[来源稳健优化](https://proceedings.mlr.press/v151/slowik22a.html)

新旧概率最大比值的对数是无穷阶 Rényi 散度。本文的任务增量是证明固定预测、相同审计解码中可构造一个目标，使任何指定掩码成为唯一选错的情况。由此概率约束在这个损失族内也是必要的。三组配对边际还给出每一掩码的精确可行端点和小预算时的最优收益斜率。[Rényi 散度原文](https://arxiv.org/abs/1206.2459) · [冻结协议](configs/icml/native_risk.md)

自适应整群抽样会依据新观测扩展样本，也有设计无偏估计。本文固定每组访问一次、原逆概率解码器及每个目标的全部评分协方差，证明一阶段新读数的内容何时无法改变后续选择，以及第四组怎样提供必要的额外自由度。[自适应整群抽样](https://doi.org/10.1080/01621459.1990.10474975) · [冻结方案](configs/icml/native_scout.md)

三组逐次读取的约束覆盖末组使用全部已见值的情形。对固定的逆概率评分，末组的观测依赖要同时满足均值的可加性及二阶矩的交互抵消。只有前两项分差贡献同属一条有界直线时才余下仿射响应。这使相同评分方差可以兼容不同的实测两两纳入概率，和固定抽样律下逐目标保持协方差的结论适用不同设置。[自适应整群抽样](https://doi.org/10.1080/01621459.1990.10474975) · [三组协议](configs/icml/native_bounded.md)

电极槽公开档案直接给出每次注流的多通道读数。这里将同协方差优化和固定模型比较转化为可复验的未读注流预测，候选统一使用三次前缀而两个域共用对象先导。KIT4 的电压差带符号但缺复数相位，Aalto 的档案包含两个空槽记录与六种对象条件。[KIT4 作者仪器说明](https://fips.fi/blog/the-d-bar-method-for-electrical-impedance-tomography-experimental-data/) · [Aalto 档案](https://doi.org/10.5281/zenodo.4475417)

提前退出网络已有序列级风险校准、任意置信度阈值及风险单调性的分析。本研究明确给出在物理读数图上一个状态能够首次退出的充要条件，并从可到达的错误状态中求出保护所有更高阈值所需的最小截止。使用这一逐单位包络时，秩校准不要求实际错误随阈值单调。实测将同一读数顺序下的各种误差带作为对照，并单独报告跨站点年份和跨板失败边界。[CALM](https://proceedings.neurips.cc/paper_files/paper/2022/hash/6fac9e316a4ae75ea244ddcef1982c71-Abstract-Conference.html) · [Fast yet Safe](https://doi.org/10.52202/079017-4124) · [冻结方案](configs/icml/native_chrono.md)

非单调损失的共形风险控制研究由稳定性约束获得期望风险保证。本文对同一完整单位中多窗口共享一个阈值，逐窗口的首个触发区间只需排序扫描，即可得到超出该单位误差预算的精确上尾阈值。秩校准控制超预算概率。PAAL 的同风险固定读数对照更省帧，限制了阈值精确性的实际价值。[非单调风险校准](https://doi.org/10.1098/rsta.2025.0068) · [PAAL 协议](configs/icml/native_regret.md)

知识梯度用下一次观察的条件期望最优决策收益给候选观测排序。本文用三模型对比的一维闭式下界给窗口排序，并在包含固定读数的序列族中校准整单位后悔概率。理论下界针对拟合的高斯模型，独立 OxWalk 比较表明下一帧方差缩减和全部剩余方差的优先级表现几乎相同。[相关正态知识梯度](https://doi.org/10.1287/ijoc.1080.0314) · [OxWalk 协议](configs/icml/native_value.md)

矩约束下的正部收益界和容量约束下的策略学习都有直接前序。本文对可全部重放的追加读数构造两个有界、评分分差均值和协方差完全相同的分布。允许用早先读值逐步决定后续读数时，仅凭这两阶矩的最优最坏收益比例仍精确等于可追加窗口的比例。一个完整目标可同时得到买和不买两种选模损失，因此另用独立拟合人群直接预测其有符号差。[矩约束](https://doi.org/10.1137/S1052623401399903) · [容量约束策略学习](https://doi.org/10.3982/ECTA13288) · [冻结方案](configs/icml/native_gain.md)

局部尺度的共形回归用预测误差尺度标准化残差。这里校准参与者待补读窗口的累计剩余损失，并根据四帧前缀预估其整段误差预算。精确分数来自最后一次不满足真实预算的补读数量。PADS 的同总读数对照中，全局学习优先级更强。事后替换指向窗口损失预测这一主要实证瓶颈。[局部尺度共形回归](https://doi.org/10.1080/01621459.2017.1307116) · [冻结 PADS 比较](configs/icml/native_batch.md)

多元 Student 条件分布随观察值更新尺度是已有结果。这里用前四帧的马氏残差对候选选模损失的条件分布作同一个标量修正，并证明即使准确匹配一阶和二阶矩，选错尾部也可使固定补读预算的优先级任意低效。独立手持手机数据的同读数对照显示，单独更新高斯方差能保留实测收益。[条件 Student 分布](https://doi.org/10.1080/00031305.2016.1164756) · [冻结检验](configs/icml/native_innovation.md)

加权共形在已知密度比的协变量移位下保证覆盖，在线自适应共形在线接收标签并更新阈值。这里将同一目标域的完整站点或工况作为重新校准单位，把标签获取的实际标量读数计入服务总量。另给出固定时间读取顺序下对硬取值域的最早停止下界和达到它的同一证书。[协变量移位](https://arxiv.org/abs/1904.06019) · [在线自适应共形](https://papers.neurips.cc/paper_files/paper/2021/file/0d441de75945e5acbc865406fc9a2559-Paper.pdf) · [冻结方案](configs/icml/native_recal.md)

部分核验共形方法通过验证候选的秩证书，恢复完整验证时的阈值。这里直接校准一个随机窗口子集上的最高错误置信度，通过单个坏窗口的最小发现概率保护原始整单位目标。该修正给出同规模单位的首次有限秩的校准读数下界，可用部分核验是否抵消扩大的单位数用实际档案读数检验。[部分核验共形](https://arxiv.org/abs/2610.10829) · [冻结协议](configs/icml/native_sparsecal.md)

分割共形推断提供可交换单位上的标准秩论证，Learn then Test 也能为任意预测器做有限样本风险校准。本文以整站点或整个工况为单位，校准所有读数子集上选错时的最高置信度。它是确保同一单位所有可到达部分状态正确提前决策的最小非负阈值，并且逐单位不超过同时分差带的对应误差。使用同一条读数路径时，这一关系给出读数支配。[分割共形推断](https://doi.org/10.1080/01621459.2017.1307116) · [Learn then Test](https://doi.org/10.1214/24-AOAS1998) · [停止方案](configs/icml/native_stop.md)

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

随机区间组合优化已有加性最坏遗憾框架。这里给出补读收益区间下乘法比值的线性规模判据，并将有效支持和方差联系到可保证的补读价值。已拟合优先级的穿戴实验仅报告留出损失。[Mastin 等](https://arxiv.org/abs/1401.7043) · [区间顶点对照](results/icml/native_gain_bounds.json)

有限总体的超几何上界和最大值的交并检验已有先例。论文将完全相同的一批读数同时用于纠错和认证实际纠错数，并比较为这项证明牺牲了多少实测收益。保证的分母是预先定义的最佳整组。[超几何反演](https://doi.org/10.1080/01621459.2014.966191) · [交并检验](https://www.public.asu.edu/~rlberge1/papers/statsci96.pdf)

筛查文献已用超几何抽样核实漏检量；当全部阳性数小于购买预算时，本文逐窗收益率就是召回率。本文进一步给出必须保留已提议集合收益时、对允许自适应购买的算法仍紧的最坏比，以及对照最多替换 d 次时的已实现收益曲线。[既有筛查方法](https://doi.org/10.1186/s13643-020-01521-4) · [预测辅助算法](https://papers.nips.cc/paper_files/paper/2018/hash/73a427badebe0e32caa2e1fc7530b7f3-Abstract.html)


## 紧预算下的加权纠错认证

预期短缺已有按阈值最小化的精确形式。金融风险限制审计利用加权抽样和侧信息估计有限总体总量。本文利用阈值把对同预算最优收益无影响的未读窗口移出抽样范围，并将逐窗锐界与任何自适应审计都面临的有限样本辨别障碍相连。两个模拟档案上的成功概率上界取决于可见信息下的允许补全。 [阈值形式](https://sites.math.washington.edu/~rtr/papers/rtr179-CVaR1.pdf) · [金融审计](https://proceedings.mlr.press/v216/shekhar23a.html) · [本稿](paper/icml2027/audit_cutoff.tex)

用逐步收紧的上下界判断均匀随机数是否落在目标值以下，已有 squeeze sampling 前序。本文在按坐标付费的 MAE 校正审计中推导了固定顺序下首次判定的精确期望价格，并构造了同一预算与同一最优对照下整窗读取和逐标量读取的认证功效差距。[Devroye 第 II 章](https://luc.devroye.org/rnbookindex.html) · [构造与实测](paper/icml2027/audit_scalar.tex)

Wang 与 Boutilier 研究以最坏遗憾驱动的效用询问，Lu 与 Boutilier 研究不完整偏好下的近似优胜者。Barceló 等证明最近邻分类的最小充分特征集一般难以计算。本文固定同一个未知标量影响全部模型，将接受标准定义为相对于可见初选模型的逐种补全收益比例。在绝对损失下每个竞争者只需检查两个标量端点。三候选的硬度归约、相差一个读数的价格区间以及精确判定与保留正收益的分离均在这一受限定义下成立。[效用询问](https://ijcai.org/proceedings/2003/46) · [近似优胜者](https://ijcai.org/proceedings/2011/58) · [最近邻的充分解释](https://arxiv.org/abs/2501.06078)

## 持续保留纠错收益的参照

保守多臂老虎机要求策略收益在各时间前缀超过给定基线的一定比例。本文使用的参照量是每一窗完整真值下最好的当前纠错收益，它随未读值变化。对给定的一组付费读数，我们给出放弃一次切换的精确成本，并计算在各前缀满足约束时，后续误差最多还能降低多少。累计余量、按收益成本比分配资源及求解背包均有先例。贡献集中在由部分 MAE 数据精确构造这些量，以及固定同一观察记录后区分当前真值缺失与未来判断误差。[保守老虎机](https://proceedings.mlr.press/v48/wu16.html) · [资源受限的个体决策](https://escholarship.org/uc/item/32m2n6pg) · [本文判据](paper/icml2027/switch_veto.tex)

一般的相对最坏后悔值可按每个情景中的最优值归一，分式规划也有成熟算法。本文归一化的是相对指定初选的改善。每个未读标量同时决定多个预测的绝对损失，这给出端点判据和逐窗可计算的精确差额。最近邻最小充分特征集的连续 ℓ₁ 情形已有 NP 完全证明，既有顶点覆盖归约的原型数量随图增长。这里将预报数固定为三并得到加性一个标量的可行界。最近邻查询中的带噪距离预言机核验的是另一种访问方式。[相对后悔值](https://doi.org/10.1016/j.disopt.2005.07.001) · [分式规划](https://doi.org/10.1287/mnsc.13.7.492) · [最近邻的最小充分原因](https://arxiv.org/pdf/2501.06078) · [带噪距离查询](https://proceedings.mlr.press/v161/mason21a.html)

知识梯度按一次测量后最优终局效用的期望增量选点。本文将可由付费真值严格核验的 MAE 增益余量作为终局效用，三种预报值提供假想回答。同一个假想回答分布下，买以改变后验期望最优决策和买以提高保证可能严格选择不同读数，而且最终保证份额的期望增量之比无界。模拟和实测实验把两者按相同预算和最终决策规则直接比较。该构造支持两个测量目标有区别，无法推出贪心在一般多步预算上近似最优。[知识梯度原文](https://doi.org/10.1137/070693424) · [预锁定比较](configs/icml/archive_acquisition.md)

Lu and Boutilier study candidate-specific regret and the potential reduction from a favorable query answer. For metric forecast losses, the candidate forecast simultaneously attains the answer ceiling against every rival on a proposed bundle. Taking the worst over still-unpurchased measurements gives the exact budget feasibility bound for the stated independent-target model. The strict dominance check gives a sufficient condition for preserving the issued forecast. The contribution concerns the attainable bound and its verification in native measurement units. [Lu and Boutilier, IJCAI 2011](https://ijcai.org/proceedings/2011/58) · [ACT5 data and apparatus](https://github.com/orajabi/ACT5-Dataset) · [Hamilton et al. tank measurements](https://github.com/sarahjhamilton/open3D_EIT_data)

Early classification has studied a minimum prediction length and nearest-neighbor forecasts at partial lengths; decision-tree certificates formalize outcomes that cannot be distinguished at a prefix. The new statement reduces the continuum of possible observations for a second-stage maximin absolute-loss choice to a Cartesian product of issued scalar values. It provides continuous-domain price witnesses while targets may remain unpaid even under the full service. A mixed reply can change the robust winner when every complete model reply selects the same forecast. [Xing, Pei and Yu, IJCAI 2009](https://ijcai.org/proceedings/2009/218) · [Buhrman and de Wolf](https://homepages.cwi.nl/~rdewolf/publ/other/tcs.pdf) · [Proof and counterexample](paper/icml2027/forecast_suffix_appendix.tex)

Gkenosis et al. (ESA 2018) optimize expected adaptive and nonadaptive order under independent Boolean test outcomes and known probabilities. Erlebach, Hoffmann and Santos de Lima (Algorithmica 2023) use instancewise smallest feasible query sets and compare online algorithms for interval sorting and selection. These supply precedents for query prices and clairvoyant comparisons. Here the reference chooses a forecast by its worst surplus on terminally unpaid targets. Scalar forecast vertices suffice to certify an observed prefix yet may underestimate the continuous adaptive depth by a factor of n. [Score classification](https://doi.org/10.4230/LIPIcs.ESA.2018.36) · [Interval queries](https://doi.org/10.1007/s00453-022-01035-6)

M4 ranks actual submitted intervals by MSIS (Makridakis et al. 2020); Gneiting and Raftery give the interval scoring rule. Sawade et al. optimize sampling for a statistical comparison; Kossen et al. improve label efficiency of risk estimation. Our replay asks which queried panels force the exact finite-archive leaderboard for every completion. A directed interval-distance bound, a feasible purchase mask and dual multipliers verify the exact M4 champion price. Deletion witnesses characterize the entire family of rival subsets that impose that price. [M4 organizer archive](https://github.com/Mcompetitions/M4-methods) · [Active comparison](https://proceedings.neurips.cc/paper/2012/hash/92fb0c6d1758261f10d052e6e2c1123c-Abstract.html) · [Active testing](https://proceedings.mlr.press/v139/kossen21a.html)

- Stark (SHANGRLA, 2020) gives assertion-based risk-limiting audits; Shekhar et al. (UAI 2023) give weighted without-replacement financial auditing; Cohen (2015) gives the multi-objective sampling envelope. We use these principles with the sharp, attainable score differences of issued forecasts and report the cost relative to proved instance-specific prices. Hung and Fithian (2019) verify population ranks under exponential-family assumptions. Aaronson (2008) studies randomized certificate complexity. Our disjoint-pool construction uses realizable alterations of one fixed forecast archive. See the M4 risk appendix for proofs and primary references.
