**物理世界智能的十三条研究路线验证报告**  
2026 年 11 月 29 日 · 首轮技术筛选 · 数字仿真与公开数据

**建议只推进一个联合方向：面对可能缺项的物理方程，怎样选择下一次数值实验？** 第 07 项给出了选择实验的理由。同一空间模态上的扩散与线性衰减可以产生完全相同的观测，再多采样时刻也不能区分。第 09 项测出了选错实验的代价。在 24 个新种子、64 次查询、真实四阶耗散的条件下，二项模型做 D 最优设计的测试误差为 8.07%，Sobol 为 7.38%。给两种策略相同的三项方程库后，误差分别降至 **0.97% 和 2.51%**。确定方程库以后，经典实验设计已经很强。真正值得检验的新增能力，是系统能否从已查询观测中识别方程库失配，并选择足以区分竞争机制的新条件。[独立复核逐种子数据](task_09/replication_3/rows.csv) · [方程识别原始结果](task_07/rows.csv)

**立项门槛。** 下一轮只需一个支持多初值的非线性 Burgers 求解器和一个独立反应扩散系统。对稀疏方程库的自适应选择，与固定宽库 D 最优、Sobol、覆盖采样及 ensemble-SINDy 竞争。预先冻结方程族、系数区间、观测噪声、32/64/128 次查询和种子。只有在至少两个独立系统上同时改善结构识别、未见初值/外力下的预测，并计入选点与重拟合成本后仍有优势，才推进独立论文。若固定宽库已达到同一水平，保留数值实验基准并结束算法主张。该门槛尚未达到。近期可复用资产是本轮公开 Burgers 轨迹、弱形式识别器和可逐次重放的选点日志。最接近的已有工作已用 E-SINDy 主动采样 Burgers 和 KS，也已有可微的 PDE 查询合成。[主动稀疏发现](https://arxiv.org/abs/2606.12182) · [PaPQS](https://proceedings.neurips.cc/paper_files/paper/2025/hash/6a1b224b153e55c40a6359f9c9fb9d8c-Abstract-Conference.html)

其余路线有两项直接影响投资决策。现成的 GFM 判别器在历史固定集上放行 835/1000 条，观测误放为 0；本轮树模型在零误放的配置只放行 173 条，通用误差判别器暂不单独立项。公开 RealPDEBench 圆柱实测分片已读取到 3990 帧，能支持稀疏观测与在线适应的小试；它与仓库自带的两个合成 HDF5 样例是不同的数据来源。[GFM 逐请求结果](task_13/rows.csv) · [实测分片标识、字段与采样值](audit/real_shard.json)

**长期研究价值与近期可验证性分别排序。** 同档并列。长期看能否产生新能力、机制能否迁移、数学问题的深度、工程用途和积累难度。近期看数据入口是否实读、简单对照能否推翻假设、既有实现与计算预算。表中未运行项的算力是建议的首批试跑上限，按本轮限额单独开展；它们没有经过计时，也不表示在该上限内能完成大模型训练。GO 表示值得进入门槛实验；PIVOT 收窄或合并主张；HOLD 保留问题；NO_GO 针对章中所述独立主张。

|任务|长期档|近期档|判断|最小判别规模与算力|影响排序的证据与取舍|
|---|---|---|---|---|---|
|01 动力学表征|第二|第二|PIVOT|32–64 条；POD 用 CPU，小型 AE/JEPA 最多 1 GPU×600 s/配置|紧凑状态可复用；PDE-JEPA 与目标无关 PDE 控制已覆盖主要动机|
|02 联合概率|第一|第二|HOLD|16×8 个未来；CPU 验证联合评分，混合模型 1 CPU×600 s|联合事件影响决策；同观测多未来要重新生成，简单分布基线很强|
|03 跨系统组合|第一|第三|HOLD|三族轮换、每目标先 8 条；小型从零模型最多 1 GPU×600 s/配置|机制组合具有长期迁移价值；预训练覆盖、对齐和算力是主要成本|
|04 多尺度耦合|第二|第二|HOLD|32 对双网格初值；先用 CPU 核收敛，耦合对照最多 1 GPU×600 s/配置|界面通量有物理意义；网格收敛和经典 AMR 对照比堆叠通道更费工|
|05 配对干预|第一|第二|PIVOT|32×4 条配对；1 CPU 生成，先以线性响应和小模型试跑|作用差可服务规划与设计；本地工况唯一，同初态多动作数据待建|
|06 长时模拟|第二|第二|PIVOT|32 条独立长轨迹；CPU 对照，1 GPU 可用于固定代理推理|计算预算直接影响使用；数值法与本地回退器构成强竞争|
|07 规律发现|第一|第一|PIVOT|8 训练＋8 测试初值/重复，另 1 条公开 Burgers；单线程 CPU 已跑|拥有独立求解验证；弱形式和候选库已能解决部分带噪任务|
|08 隐状态感知|第一|第二|HOLD|约 32 条模拟轨迹、先 2 个布局；CPU 插值/POD/EnKF|可观性连接测量和预测；真实速度可读，隐藏真值受传感器限制|
|09 自主数值实验|第一|第一|GO|32/64/128 次查询，首轮 16、复核 24 种子；单线程 CPU 已跑|能改变获取的数据；收益随方程库而反转，值得与 07 联合验证|
|10 模型规划|第一|第三|HOLD|1 个数字环境、约 32 初态；CPU 解析 MPC 与真模拟器|选择行动是独立能力；同预算闭环与强 MPC 对照尚缺|
|11 逆向设计|第二|第二|PIVOT|约 32 条二维条件；CPU 稀疏 FEM 对照，生成推理最多 1 GPU|材料和结构设计有直接用途；独立有限元和成熟生成基线抬高门槛|
|12 持续适应|第二|第二|PIVOT|先 8 条适配轨迹/环境，A→B→A；CPU 在线辨识|真漂移和回访有工程意义；在线辨识与经验回放便宜有效|
|13 可靠性验证|第三|第一|NO_GO|500 拟合＋500 校准＋1000 测试；CPU，72 条直接重算|已有冻结代理与判别器，验证便宜；新通用判别器未建立独立优势|

**资产与证据范围。** 新建指定的 womo 工作目录，对 PRJ、OLD-PRJ、OLD-OLD、PAPER、MATMAT、NHP-FNO-artifacts 做了文件名和限大小的代码/研究文本检索。**DiPred、XPF 均为 NOT_FOUND**，当前没有可核实的数学定义、权重或训练语料。GFM 是构网型变换器。已有 matching 实现按 ω=ω₀+α(Vdc−Vref) 更新角度。v14 把 q11 工况、初态和指令映射至 0.2 s 的七通道波形，仿真参考为 full53 数值积分。10,000 个唯一请求、200 个 HDF5 分片共 8.59 GB，本轮只读复用。SPS 有两个已确认含义：GFM 工程中是 Simscape Electrical Specialized Power Systems 开关电路；DAB 工程中是 single-phase-shift 调制，特征实现含 Vin·R·d(1−d)/(2fsL)。两者都没有证据表明是 DiPred 或 XPF 的概率模块。另有 FNO、历史代理权重、实测对照和训练记录，原项目的历史测试暴露随资产继承。[资产清单](audit/local_assets.json) · [matching 方程实现](../GFM-single-sr/simulink/sps_matching_gfm/matching_control_step_hardware_v3.m) · [DAB 特征实现](../../OLD-PRJ/DAB-PFMNN/dab-base/_shared/dab_data.py) · [冻结数据说明](../GFM-single-sr/v14_200khz_200ms/README.md)

**执行范围。** 先审计十三项协议和直接前序，再选择 07、09、13 三项。07 和 09 各包含同一假设下的补充复核。实验进程按运行记录合计约 **148.2 秒**，含一次结果序列化失败后的重跑；初次启动器因本机缺少 GNU time 在计算开始前退出，随后用系统资源计数器记录时间和内存。实验全用 CPU、数值库单线程，未提交 GPU。PATH 中的旧 qzcli 缺少 auth/res 子命令；改用已安装的 v0.6.1 后，认证与资源查询在平台连接处失败。三项试验均未依赖这个入口。各章目录中的 sources.json 记录作者入口与抓取状态，data.json 记录版本、许可、字段、单位、步长、大小及读取层级；缺字段处保留未核状态。原始数据网络读取主要是两次各 392.4 MB 的实测分片，其余以小包或局部范围读取为主；临时分片在读完后释放。单项配置、种子、划分、执行命令、环境版本、stdout、stderr、退出状态、CPU 用时和峰值内存保存在对应任务 runs 目录。未运行的路线标为 NOT_RUN，外部访问受限另记 BLOCKED，研究假设标为 HYPOTHESIS。[执行入口](audit/run.py) · [来源收据](audit/sources_index.json) · [公开样本实读记录](audit/data_probes.json)

## Task 01. 动力学充分与控制充分的物理表征学习

**PIVOT · NOT_RUN。** 建议把研究问题收窄为“在观测受限时，哪类表征保留候选动作的相对价值”。PDE-JEPA 已直接比较预测导向与重建导向的表征，其方案包含掩码潜变量预训练、几何投影和参数相关动力学预测，并评价参数外推。DINO-WM、V-JEPA 2 和 JEPA-WMs 已把动作条件潜空间用于规划。更直接的 PDE 工作已冻结动作条件 JEPA，并用 MPPI 与动能探针跟踪目标。再做一次 AE 对 JEPA 的单步误差表，独立贡献有限。[PDE-JEPA](https://arxiv.org/abs/2609.34715) · [PDE 潜空间控制](https://arxiv.org/abs/2607.21644) · [JEPA-WMs 的模型、目标与规划器消融](https://arxiv.org/abs/2512.24497)

**HYPOTHESIS 与判别实验。** 当观测由高能但控制无关的模态主导时，最小化平均场误差可能舍弃低能的受控模态。构造两个具有近似自由演化、但动作响应不同的状态；分别测未来场误差和固定规划器的动作排序。先取 32–64 条 PDE 轨迹，按完整初值与参数分组；POD+DMD、AE+同预测头、预测 AE、VAE、JEPA 在相同潜维、解码器和优化步数下比较。压缩比 4/16/64，时域 1/8/32；训练和冻结编码器两种设置分开。RAE 仅在明确冻结的表征编码器及解码器定义后加入。低维非线性模型若能被 POD 加简单算子追平，优先保留可解释模型。[实验协议](task_01/protocol.json)

**数据与下一步。** 已读取 PDEBench Burgers 单黏性分片的 tensor[10000,201,1024]，时间坐标数组却长 202；前两坐标相差 0.01，构窗前须核对尾端。DaRUS 总目录 v8.0 约 3.90 TB、CC BY 4.0。JEPA-WMs 的 HF API 可读，目录约 11.08 GB、CC BY 4.0、gated=auto，匿名读取返回 401，动作数据部分 **BLOCKED**。近期可从简单受控 PDE 生成上述成对状态，固定规划器实测成功率，再决定是否投资视觉编码。自由演化实验只能评价预测充分性。[PDEBench 官方发布](https://darus.uni-stuttgart.de/dataset.xhtml?persistentId=doi:10.18419/darus-2986) · [JEPA-WMs 数据](https://huggingface.co/datasets/facebook/jepa-wms) · [本章数据核查](task_01/data.json)

## Task 02. 高效联合概率物理世界模型

**HOLD · NOT_RUN。** PNO 已用函数空间严格适当评分学习分布；NPPC 已通过一次参数预测估计后验主变异方向。PDE-Refiner 以迭代去噪提高长时滚动；函数流匹配和 NAGO 进一步研究函数空间传输和采样效率，其中 NAGO 的目标包含随机 PDE 不变测度。条件联合未来、逆问题后验和长期不变测度有不同的条件信息，不能互换评测结果。现有证据削弱了“单次输出低秩基即创新”的主张。[PNO](https://arxiv.org/abs/2502.12902) · [NPPC](https://papers.nips.cc/paper_files/paper/2023/hash/74fc5575632191d96881d8015f79dde3-Abstract-Conference.html) · [PDE-Refiner](https://papers.neurips.cc/paper_files/paper/2023/hash/d529b943af3dba734f8a7d49efcb6d09-Abstract-Conference.html) · [NAGO](https://arxiv.org/abs/2610.38273)

**HYPOTHESIS。** 隐藏外力只有少数连续自由度时，低秩加对角噪声可用一次参数推断产生许多相关样本；若隐藏外力随机取相反方向，单高斯会给两个峰之间的低密度轨迹分配质量。最便宜的反例是两个等边际、反相关结构的场，逐点 CRPS 相同而联合越界概率不同。已有 GFM 每个 q11 唯一，PDEBench 同一确定性方程的一条轨迹也无法提供此分布；本地 DiPred/XPF 缺失。DiffPhyCon 可提供受控求解器，另需指定并记录真实的随机机制。[DiffPhyCon](https://github.com/AI4Science-WestlakeU/diffphycon) · [资产与数据](task_02/data.json)

**判别实验。** 先以 16 初值×8 独立外力核对评分，再以约 128×32 训练，测试留整初值并增加每条件参考样本。依次设置单峰外力、双峰外力、相关长度变化；隐藏参数与模型误差另分场景。比较点预测、对角、低秩、混合高斯、经验 ensemble、PNO，最后加条件流或扩散。对每个独立条件报告能量分数、变差函数分数、联合事件 Brier、峰覆盖和时空相关误差，既固定采样数也固定含参数推断的总时间。少量未来只检验常见事件。只有预算匹配后明确赢过混合高斯和 PNO，才值得投入独立论文；最先实施的是评分器反例和同条件重采样。[协议](task_02/protocol.json) · [作者实现及其他前序](task_02/sources.json)

## Task 03. 跨物理系统基础模型与组合泛化

**HOLD · NOT_RUN。** Poseidon 已利用半群关系预训练并研究下游迁移；DPOT 和 Walrus 提供多系统代理及权重。PROSE 和 PDEformer-2 更进一步使用方程信息，后者的作者报告约 40 TB 预训练语料。目标族的名称不同不足以建立组合泛化；例如单独训练过可压 Euler 的黎曼问题后再测试相近初值，只能回答分布迁移问题。[Poseidon](https://arxiv.org/abs/2405.19101) · [DPOT](https://github.com/HaoZhongkai/DPOT) · [Walrus](https://github.com/PolymathicAI/walrus) · [PROSE](https://github.com/felix-lyx/prose) · [PDEformer-2](https://github.com/functoreality/pdeformer-2)

**数据与污染审计。** Poseidon 官方集合把 CE-RP、CE-CRP、CE-KH 等列为训练资产；仅 CE-RP 目录已达 68.83 GB，数据和 Tiny 权重卡为 CC BY-NC 4.0。DPOT 权重目录 20.41 GB，Walrus 10.29 GB，均是整目录计数。The Well 与这些模型的数据采用情况必须逐项映射到方程项、初值生成器及离散网格。现有材料只确认部分正重叠，未取得能排除所有目标组合的逐样本去重证据，预训练模型的“全新系统”比较 **BLOCKED**。可从零训练合成控制组。[Poseidon 集合](https://huggingface.co/collections/camlab-ethz/poseidon-664fa125729c53d8607e209a) · [预训练数据样本目录](https://huggingface.co/datasets/camlab-ethz/CE-RP) · [核查记录](task_03/data.json)

**HYPOTHESIS 与下一步。** 对输运、扩散、反应三种可分项，按项建模能降低未见组合的适配代价。先选择可对齐的一维标量系统，两族训练、一族留出并轮换三次；再训练单项和部分双项，专门留出未见组合，与已见项但新系数的结果分别报告。按方程生成器和参数区间划分；每个目标用 8/32/128 条轨迹，比较单任务 FNO、多任务 FNO、符号分裂步、共享潜动力学、冻结编码器、轻量/全量微调；各组控制样本总量。先核对分裂误差与负迁移，再比较零样本、少样本误差和预训练摊销。当前优势是算子经验和可控生成，训练通用大模型的成本及证据均不足。[协议](task_03/protocol.json)

## Task 04. 多尺度与多物理场耦合世界模型

**HOLD · NOT_RUN。** LAMP 已学习网格与计算分配，WDNO 用小波扩散处理多尺度，MeshGraphNets 学习网格动力学。CoDA-NO 直接将物理变量作为 token 处理跨变量作用并测试多物理适配。因此“双路网络联合预测两个通道”的贡献很小。可检验的问题是局部热通量或界面运动能否决定哪里值得加密，以及这个决定是否经得起跨网格测量。[LAMP](https://github.com/snap-stanford/lamp) · [WDNO](https://github.com/AI4Science-WestlakeU/wdno) · [CoDA-NO](https://arxiv.org/abs/2403.12553) · [MeshGraphNets 作者仓库](https://github.com/google-deepmind/deepmind-research/tree/master/meshgraphnets)

**数据证据。** Gray–Scott 局部实读分片有 A/B 两个浓度场，形状 20×1001×128×128；作者代码说明的积分步为 1，存储时间轴前两值为 0 和 10。Rayleigh–Bénard 分片含浮力、压力、二维速度、Ra、Pr，保存间隔 0.25，512×128；不能把它当 128² 各向同性图像。HF 目录分别约 158.0 和 370.0 GB，均 CC BY 4.0。BubbleML 2 提供沸腾多场 HDF5 与工况 JSON，约 2.55 TB，CC BY-NC-SA 4.0；LagrangeBench 的 8.37 GB 发布是粒子数据，位置、边界与采样 stride 需按算例解释。后两者本轮仅审计目录。[Gray–Scott](https://huggingface.co/datasets/polymathic-ai/gray_scott_reaction_diffusion) · [Rayleigh–Bénard](https://huggingface.co/datasets/polymathic-ai/rayleigh_benard) · [BubbleML 2](https://huggingface.co/datasets/hpcforge/BubbleML_2) · [LagrangeBench](https://zenodo.org/records/10021925) · [实读字段](audit/data_probes.json)

**HYPOTHESIS 与下一步。** 先在双组分系统以 32²/64² 独立求解核对耦合接口，再在有移动相界面的单个工况族测试局部加密。建议每网格先 32 条配对初值，留出热边界条件和几何；粗细网格的参考解须独立收敛。比较经典 AMR、同成本固定网格、每场独立预测、直接耦合 U-Net/FNO 和小波模型，消融反馈通道；测界面位置、两侧热通量、各频带误差、守恒、峰值内存与吞吐。若收益仅来自平滑细节或相同局部精度下经典 AMR 更快，停止独立模型路线。核心成本在可信的双网格参考解。[协议](task_04/protocol.json) · [数据条件](task_04/data.json)

## Task 05. 可干预与反事实物理世界模型

**PIVOT · NOT_RUN。** DiffPhyCon 和 CL-DiffPhyCon 已在受控物理环境中生成动作或状态序列并研究闭环；动作条件潜预测也已有 PDE 实验。WhatIf 更直接研究相同物理情形的动作对比，用配对模拟干预评价反事实差异，应用为物体操作。可保留的问题是连续场中同初态、同外生扰动下的响应差能否跨参数和动作组合迁移。[DiffPhyCon](https://arxiv.org/abs/2407.06494) · [CL-DiffPhyCon](https://github.com/AI4Science-WestlakeU/CL_DiffPhyCon) · [WhatIf](https://arxiv.org/abs/2611.33745)

**数学与资产。** 对线性系统，响应是传播算子与外力的卷积，叠加原理给出极强基线。Burgers 的输运项则使两动作的联合响应取决于状态。若 G(X,A) 完全自由，写成 F(X)+G(X,A) 本身没有可检验的结构约束；需固定 G(X,0)=0、容量或跨环境共享方式。GFM v14 有 hold、阶跃、斜坡及组合共六类指令，但其 10,000 个 q11 请求唯一。协议没有为每个初态分配完整反事实动作组；普通日志无法补齐配对。[本地生成协议](../GFM-single-sr/v14_200khz_200ms/protocol/INPUT_FREEZE.json) · [数据审计](task_05/data.json)

**HYPOTHESIS 与下一步。** 在小幅干预区用一阶响应基，在大幅区加状态依赖项，是否比同容量直接条件模型更准确排序动作？优先用受控 Burgers 的 32 初值×4 动作，包含零动作并保存物理参数、初值 ID、外力、种子和全轨迹。比较直接条件 FNO/U-Net、线性响应、加性或门控模型，加入动作打乱和去动作基线。按完整初值、未见动作形状及参数区间留出，分别测响应差误差、非线性交互余项和动作排序。只在配对响应优势能传至第 10 项闭环时扩大到 256×8。仿真反事实的外部适用范围受求解器限制。[协议](task_05/protocol.json) · [PDEControlGym](https://github.com/lukebhan/PDEControlGym)

## Task 06. 长期稳定模拟与自适应计算世界模型

**PIVOT · NOT_RUN。** PDE-Refiner 已把频谱中小幅成分和长期滚动稳定性联系起来；LAMP 分配空间计算，Error-Conditioned Neural Solvers 直接用 PDE 残差场迭代修正，还讨论了病态情形下残差与解误差脱节。简单的自适应步长、步长加倍、固定细化和成熟求解器均须进入成本比较。[PDE-Refiner](https://papers.neurips.cc/paper_files/paper/2023/hash/d529b943af3dba734f8a7d49efcb6d09-Abstract-Conference.html) · [误差条件求解器](https://arxiv.org/abs/2606.27354) · [APEBench](https://github.com/tum-pbs/apebench)

**HYPOTHESIS 与最小协议。** 对相同预测器，按事先可测的局部缺陷选择代理或高精度步进，能否在相同统计模拟误差下减少总耗时？首轮仅切换求解分支。可用 PDE-FIND 的 KS 算例或 APEBench 生成 32–64 条独立长轨迹，扩展到训练时域的 2/4/8 倍，在相同物理时间记录相关性首次跌破门限、能谱、高频耗散、吸引子统计和运行成本。固定步长、等次数细化、多步训练、传统误差控制与混合方案使用同一参考解；计入判据计算、回退、内存与预热。动力学冻结会给出稳定却错误的低方差轨迹。[数据](task_06/data.json) · [协议](task_06/protocol.json)

**实际边界。** 第 13 项测得本地 GFM 常驻代理/回退的时间，但其单次 0.2 s 输出不提供长期混沌滚动证据。最有价值的下一步是先画出同一 KS 方程下固定两档时间步的误差–成本前沿；若传统步长控制已达到目标，则把本项留作其他路线的成本基线。独立论文需证明长时统计和全成本双重改善。[本地代理及回退](../GFM-single-sr/v14_200khz_200ms/experiments/surrogate/README.md)

## Task 07. 物理规律发现与机制推理

**PIVOT · 已运行。** 推荐与 09 合并研究“应怎样激励系统才能辨识机制”。PDE-FIND 已用稀疏回归发现 PDE，Weak SINDy 已证明积分弱形式能改善噪声鲁棒性；MDBench 比较了 63 个 ODE、14 个 PDE，线性方法在其 PDE 实验中很有竞争力。主动 E-SINDy 已在 Burgers 和 KS 中选择信息量较大的观测区域。“从带噪场恢复稀疏项”及“主动学习＋方程发现”均已有直接前序。[PDE-FIND](https://github.com/snagcliffs/PDE-FIND) · [Weak SINDy](https://arxiv.org/abs/2007.02848) · [MDBench](https://arxiv.org/abs/2509.20529) · [主动 E-SINDy](https://arxiv.org/abs/2606.12182)

**哪个实验能推翻充分性主张？** 周期系统取 uₜ=−0.5uₓ+0.08uₓₓ，候选列为 u、uₓ、uₓₓ 和 ∂ₓ(u²/2)。若训练初值只有波数 1，则 uₓₓ=−u，扩散与线性衰减在全部训练时刻等价。改变相位、采样得更密或使用精确导数，都不能消掉这个等价类；换波数可以。协议 A 告知正确的两项，只估参数。B 使用干净解析导数并搜索结构。C 仅用带噪状态，分别用点差分和时空弱形式构造方程，训练数据内部用 BIC 选项。每次 8 个训练初值、有 12 个重复、96 点、41 帧、Δt=0.02；噪声为训练场 RMS 的 0/1/5%。另 8 个独立初值取波数 2、3、5，既算自由演化，也施加已知 0.3cos(3x) 外力。真值用傅里叶传播，候选滚动用四阶差分与 RK4，统计的是末时刻逐轨迹相对 L2 的均值，再取重复间中位数。[代码](task_07/experiment.py) · [配置](task_07/config.json) · [全部条件](task_07/result.json)

|训练条件与可见信息|正确非零项／重复|新初值自由误差|新初值加外力误差|
|---|---:|---:|---:|
|单模，B 解析导数|0/12|94.77%|93.44%|
|单模，C 弱形式，5% 噪声|0/12|95.01%|93.48%|
|多模，B 解析导数|12/12|0.018%|0.018%|
|多模，C 点差分，5% 噪声|0/12|55.74%|53.12%|
|多模，C 弱形式，5% 噪声|12/12|1.00%|0.98%|

干净设计矩阵的秩由 3 升至 4。单模 B 选中了同训练数据相容的另一解释；失败的具体方程受平局处理影响，不可辨识性本身有解析证明。多模、无噪、C 弱形式也出现了反例：精确支撑 0/12，但新初值误差约 1.01%。第一重复多选的反应系数约 0.000063；积分和离散偏差、BIC 将重叠的测试函数视为独立数据，均可能影响模型阶数。不能把“预测很准”直接写成“方程发现成功”。[逐种子系数与误差](task_07/rows.csv)

**在公开非线性数据上的复核。** 作者的 Burgers 文件有 256×101 个场值，Δx=0.0625，Δt=0.1。整条轨迹用于拟合，C 只看状态，使用同一四项库；独立生成 8 个新初值，在有/无已知外力两种条件下，使用 192 点去混叠谱方法加 DOP853 生成参考，96 点差分 RK4 推进被识别的方程。5% 噪声时，弱形式在 **8/8 次噪声重复**恢复正确两项，自由/受迫误差为 **0.158% / 0.156%**；点差分为 0/8、20.27% / 20.32%。直接用真系数的受迫离散误差约 0.137%。无噪时两种方法也都多选了项。八次噪声实现共用一条公开训练轨迹，测试是按作者方程生成的合成样本。没有在不同物理参数上验证结构迁移，也未复现完整 WSINDy 超参数搜索。[作者算例](https://github.com/snagcliffs/PDE-FIND/blob/master/Examples/Burgers.ipynb) · [复核配置](task_07/burgers/config.json) · [复核结果](task_07/burgers/result.json)

**数据可用性与下一步。** MDBench 的 processed.zip 为 475.9 MB，raw.zip 为 8.83 GB，Zenodo 记录标 MIT。已从压缩包读出一个四变量 ODE 的 t/u/du 和一个通道流 PDE 的 9×9×50×2 数组。作者明确 ODE 的 du 可来自真方程，PDE 的 du 来自干净轨迹差分；在 C 中两者都应隔离。CLEVRER 提供事件和反事实问答，可以测试概念解释，训练视频约 12.35 GB，没有连续场导数。下一步向查询策略提供多个可区分方程假设，在盲留的初值和外力上检验。现成弱形式已构成进入门槛，独立提出新的识别器优先级低。[MDBench 数据与格式](https://github.com/gryaklab/mdbench) · [Zenodo 发布](https://zenodo.org/records/17611099) · [本章数据记录](task_07/data.json)

## Task 08. 隐状态、多模态与物理世界感知

**HOLD · 模型实验 NOT_RUN，真实数据读取成功。** DiffusionPDE 以生成先验处理部分观测；UniPDE-Bench 直接用噪声白化后的观测 Jacobian 分析可恢复方向。Physion++ 用物体交互检验隐藏物理属性的视觉读出。方向可观性本身已有直接研究；值得保留的问题是哪些可恢复的场分量实际改善未来预测，尤其在传感器布局改变时。[DiffusionPDE](https://github.com/generativepde/DiffusionPDE) · [方向可恢复性](https://arxiv.org/abs/2609.12493) · [Physion++](https://dingmyu.github.io/physion_v2/) · [数据许可附录](https://papers.neurips.cc/paper_files/paper/2023/file/d3e8011c912e651ab2a76e7935a1e464-Paper-Datasets_and_Benchmarks.pdf)

**真实与合成资产。** RealPDEBench 官方 HF 目录约 782.83 GB，CC BY-NC 4.0。读取固定 revision 的 392,398,616 字节圆柱实测分片，首个 record batch 为 9937.h5，u、v、vo 各 3990×64×128；已按 float32 解码，时间坐标从 0.05 到 19.995，间隔 0.005。发布的 channels.json 把实测主字段列为 u、v，数值侧另有 p；实测分片内还存有 vo。没有独立实测压力可据此评价压力恢复。已有本地 55,705,600 字节训练包残片在第一个成员即截断；比赛启动包 README 明确两条示例均为合成数据。Physion++ 官方训练包 29.92 GB，readout 包 2.97 GB，CALVIN debug 包 1.30 GB，本轮未加载。Physion++ 作者在论文附录为数据及配套代码指定 MIT 许可。跨模态实验还需统一事件、时钟和坐标。[真实发布](https://huggingface.co/datasets/AI4Science-WestlakeU/RealPDEBench) · [实读样本、哈希与时间轴](audit/real_shard.json) · [本地启动包说明](../REALPDE/realpde_t2_starting_kit_v6/README.md) · [数据审计](task_08/data.json)

**HYPOTHESIS 与判别协议。** 若不同时刻的观测能激励互补的状态方向，加入过去帧可降低遮挡区未来速度误差。先用公开模拟场构造 5%/25% 固定和随机布局，历史 1/4 帧；随后加 1%/5% 噪声、连续遮挡及 16 帧历史。以空间插值、POD 回归和 EnKF 为强基线，再比较掩码 U-Net/FNO、条件扩散。先以约 32 训练轨迹核对输入、按整轨迹和参数留测试，再留未见布局。只用过去信息做过滤；允许未来帧的平滑单列。分别评已测区域、遮挡区域、未来场误差、后验覆盖和宽度。若两种隐状态产生同一观测，要求后验保留两者。下一步是先在真实 PIV 已测区域人为留出传感器，检查插值与时间历史的真实收益；只有迁移到新布局仍有效才扩大。[协议](task_08/protocol.json)

## Task 09. 主动感知与自主数值实验

**GO · 已运行；与 07 联合晋级。** AL4PDE 已比较求解器在环的参数及初值选取，PaPQS 已优化带批次多样性的期望信息增益，Deep Adaptive Design 已学习序贯设计策略。主动 E-SINDy 已针对方程发现评估观测区域选择。因此，本轮考察的是采样准则与候选方程库错误之间的相互作用。新增研究贡献仍为 HYPOTHESIS：能否通过少量诊断查询察觉缺项，再利用主动设计提高样本效率。[AL4PDE](https://arxiv.org/abs/2408.01536) · [PaPQS](https://proceedings.neurips.cc/paper_files/paper/2025/hash/6a1b224b153e55c40a6359f9c9fb9d8c-Abstract-Conference.html) · [Deep Adaptive Design](https://proceedings.mlr.press/v139/foster21a.html) · [主动方程发现](https://arxiv.org/abs/2606.12182)

**实验如何查询。** 一维周期系统的单一傅里叶模态满足 a′=−(r+νk²+βk⁴)a。策略从 12 个波数和 32 个观测时刻中选 (k,t)，再调用 DOP853 求出该模态幅值并加标准差 0.04 的观测噪声。每次调用与解析传播核对；模型只得到所选条件和带噪幅值。所有策略共享 4 个初始设计，之后每 4 次查询重拟合一次。随机、扰动 Sobol、分批拉丁超立方、最远点覆盖、局部 Fisher D 最优使用相同候选池、推断先验边界与预算。测试为独立的 128 个三模混合初值和连续观测时刻，按 Parseval 等式计算整体相对 L2。测试标签只供评估。该模态子空间在所设线性方程中闭合，求解器实际积分的是单模 ODE，未测量二维求解器加速。[代码](task_09/experiment.py) · [查询顺序及观测](task_09/queries.csv) · [完整配置](task_09/config.json)

**首轮，16 个配对种子。** 以下为各环境测试相对 L2 的均值，单位为 %。二项库只拟合 r 和 ν。

|真实衰减与查询数|随机|Sobol|分批 LHS|最远点|D 最优|
|---|---:|---:|---:|---:|---:|
|二阶，64 次|1.60|1.98|1.93|1.70|**1.05**|
|四阶，64 次，拟合时缺项|7.74|7.58|**7.53**|7.83|8.76|

二阶时 D 最优相对 Sobol 的配对平均差在 32、64、128 次均为负。遗漏四阶项时，32 次的误差反而高出 3.46 个百分点，64 次高出 1.18 个百分点，128 次差值的配对区间跨零。D 最优的取点对假定模型更有信息，但可能未充分覆盖揭露模型偏差的区域。选点频率和每次求解耗时均保存在原始流水中。[首轮结果与配对区间](task_09/result.json) · [逐种子误差和时间](task_09/rows.csv)

**独立复核，24 个新种子。** 首轮结果出来后，固定新种子、原预算和训练协议。对 Sobol、最远点和 D 最优同时开放第三个 k⁴ 系数；再加一个真实衰减率含 k³ 的机制，候选库不含精确的 k³ 项。下表为 64 次查询，末列是 D 最优减 Sobol 的逐种子配对差，经种子重采样得到的 95% 区间，单位为百分点。

|真机制|拟合项数|Sobol %|最远点 %|D 最优 %|差值 95% 区间|
|---|---:|---:|---:|---:|---:|
|二阶|2|1.85|1.41|0.88|[−1.37, −0.56]|
|二阶|3|2.07|1.47|0.98|[−1.57, −0.60]|
|四阶|2|7.38|7.46|8.07|[+0.12, +1.20]|
|四阶|3|2.51|1.81|0.97|[−2.13, −0.94]|
|三次幂模态耗散|2|4.79|4.68|4.84|[−0.47, +0.48]|
|三次幂模态耗散|3|2.74|2.05|1.39|[−1.98, −0.76]|

![独立复核在三档查询预算下的配对误差差值，零线以下表示 D 最优误差较低](task_09/query_comparison.png)

四阶真值、宽库、64 次时，D 最优的查询、重拟合、选点耗时中位数分别为 18.5、13.4、3.4 ms，总计时中位数 35.6 ms；Sobol 总计时中位数 59.2 ms。定时包括查询循环三部分，共享的测试集生成与最终离线评估排除在策略成本之外。策略还会改变被选问题的积分难度，不能把全部时间差归因于获取函数。区间描述这些数值环境中的种子差异，多个预算和机制未做多重检验校正。[三项库原始结果](task_09/replication_3/result.json) · [二项库独立复核](task_09/replication_2/result.json)

**筛选结论。** 已有证据足以推翻“同预算 D 最优在缺项时也普遍较好”。加宽方程库修复了本例中的主要损失，甚至能在有限波数范围内近似三次幂衰减；尚未学会自主发现缺项。优先把固定宽库 D 最优作为下一轮必须战胜的对手。下一阶段在不可约为独立模态的非线性 PDE 上，按查询预算、真实求解时间、参数与结构混淆率共同决策，同时保留随机探索和固定网格覆盖基线。[协议](task_09/protocol.json) · [独立测试的种子和机制](task_09/replication_3/config.json)

## Task 10. 世界模型驱动的自主规划与物理控制

**HOLD · NOT_RUN。** DINO-WM、V-JEPA 2、JEPA-WMs 和 TD-MPC2 已覆盖从学习动作条件动力学到数字任务规划；JEPA-WMs 已系统比较编码器、训练目标和规划器。针对 PDE，DiffPhyCon、CL-DiffPhyCon 以及冻结 JEPA 加 MPPI 都是直接竞争方法。新增价值只能由真实数字环境中的闭环任务结果建立。[JEPA-WMs](https://arxiv.org/abs/2512.24497) · [TD-MPC2](https://github.com/nicklashansen/tdmpc2) · [PDE 控制实验](https://arxiv.org/abs/2607.21644) · [闭环扩散控制](https://github.com/AI4Science-WestlakeU/CL_DiffPhyCon)

**HYPOTHESIS 与数据。** 只在影响动作排序的模态上降低预测偏差，可能比平均降低全场误差更有利于控制。选一个受控一维热方程或 Burgers 数字环境，先以解析/高精度 MPC 得到可达目标和参考代价。PDEControlGym 是模拟器，需实际调用 step；TD-MPC2 的 HF 数据卡列约 147.73 GB、MIT，离线状态动作只适合拟合；JEPA-WMs 部分数据受账户控制。本地 GFM 历史控制日志和第 13 项误差回放都不提供本协议的闭环回报。[PDEControlGym](https://github.com/lukebhan/PDEControlGym) · [TD-MPC2 轨迹](https://huggingface.co/datasets/nicklashansen/tdmpc2) · [数据清单](task_10/data.json)

**最小判别实验。** 先取约 32 个独立初态和若干目标，固定动作界限、模型调用上限、交互次数、规划时域与候选数。固定 CEM 或 MPPI 换真实求解器、线性近似和学习模型；固定模型对比直接策略、CEM 与适用梯度 MPC。规则控制和经典 MPC 必须实跑。每一步只执行选中的第一动作，再取新观测重规划；报告终点成功率、积分跟踪代价、能量、延迟和扰动后的恢复，给出逐初态配对差。经典 MPC 足以达到目标时，优先把学习世界模型用于更难的部分观测条件。下一步是确立数字环境的可达性和真模拟器同规划器基线，再决定是否训练潜模型。[协议](task_10/protocol.json)

## Task 11. 生成式物理逆向设计

**PIVOT · NOT_RUN，数据行已实读。** TopoDiff 已生成载荷和体积分数条件下的结构；OAT 已处理形状与分辨率变化；后继 TopoDiT 的作者模型卡还比较了多样本加局部优化。DiffuMeta 以代数语言表示材料拓扑并生成满足目标的候选。逆问题基准里的参数反演有给定观测和既存真值，工程设计则容许多个不同有效解，两类任务应各自评价。[TopoDiff](https://decode.mit.edu/projects/topodiff/) · [OAT](https://arxiv.org/abs/2510.23667) · [TopoDiT 模型卡](https://huggingface.co/OpenTO/TopoDiT) · [DiffuMeta](https://doi.org/10.1038/s42256-026-01218-8)

**数据与独立物理验证。** OpenTO 公开目录为 2.22 GB，实读 2.70 MB 的 NITO_test parquet，含 topology、loads、boundary conditions、volume fraction、aspect ratio。这个分片的字段没有独立 FEM 柔顺度真值，使用前应重新组装刚度矩阵。卡未明确总体数据许可；TopoDiT 权重的 MIT 标签不能代替数据许可证。TopoDiff 有作者 Dropbox 入口；DiffuMeta 的 Zenodo 约 1.65 MB 是代码归档，真正的数据和权重位于 ETH，DataCite 数据 DOI 标 CC BY 4.0，ETH 实际文件访问 **BLOCKED**，未核压缩包大小。TopoDiT 权重目录已核，所查后继代码地址未解析，未记复现。[OpenTO](https://huggingface.co/datasets/OpenTO/OpenTO) · [DiffuMeta 作者代码](https://github.com/li-zhengz/DiffusionMetamaterials) · [数据 DOI 注册记录](https://api.datacite.org/dois/10.3929/ethz-b-000746797) · [本章数据核查](task_11/data.json)

**HYPOTHESIS 与下一步。** 在虚拟二维线弹性设计中，生成初值可能在给定独立求解次数内缩短优化收敛时间。先以约 32 个按几何、载荷、边界和性能目标分组的条件，对比最近邻、多起点随机、均匀密度 SIMP、代理优化、生成初值＋相同 SIMP 步数；若可辨别再扩至 128–512 条。独立 FEM 检查边界反力、体积分数、柔顺度、连通与网格收敛；用第二套网格再验排名，按已验证合格设计计算多样性及距训练集最近邻距离。若相同全成本下检索初值追平，不推进生成优势。当前最有信息价值的行动是验证同一公开样例在独立 FEM 和 OAT 求解器下的一致性。[协议](task_11/protocol.json)

## Task 12. 持续学习与环境自适应世界模型

**PIVOT · NOT_RUN。** CoDA 已从多环境中学习上下文并用少量观测适应；近期针对演化 PDE 的持续学习工作已将经验回放作为强基线，在输运扩散、Burgers 和 Navier–Stokes 上研究遗忘。Poseidon/DPOT 的任务适配也须列入静态迁移基线。作者 CoDA 代码是 yuan-yin/CoDA。[CoDA 论文](https://proceedings.mlr.press/v162/kirchmeyer22a.html) · [作者实现](https://github.com/yuan-yin/CoDA) · [演化 PDE 的持续学习](https://doi.org/10.1007/s44379-026-00085-9)

**HYPOTHESIS 与数据。** 当隐藏黏性连续变化且部分可观时，基于过去观测识别局部参数，再检索旧环境上下文，是否比小窗口在线最小二乘更快恢复预测？PDEArena 有参数条件轨迹；所抽分片中 dt 字段为 1.5，t 前两值却为 18 和 19.52727，跨环境误差比较应使用实际帧坐标。RealPDEBench 有真实速度序列；后者的不同工况和跨设备差异不能自动标为同一条轨迹内的漂移。本地比赛启动包实现 predict→observe→update，可核接口，两个样例为合成。真实圆柱分片已验证可读，但没有从该分片识别出 A→B→A 参数真值。可沿用 08 的测量模型并单独估计环境参数。[RealPDEBench 官方数据](https://huggingface.co/datasets/AI4Science-WestlakeU/RealPDEBench) · [本章数据](task_12/data.json)

**判别协议。** 先在可控扩散方程中分别生成“回合之间 A→B→A”和“同轨内 ν(t) 连续变动”，后者由一条连续积分产生。冻结模型、滑窗物理参数辨识、上下文适配、微调、LoRA、回放和全重训在相同标签可见性下对比。按环境和完整轨迹划分，8/32/128 条适配轨迹，不向算法披露切换时刻和真实参数，每步先预测再记分，再观察并更新。记录恢复时间、更新成本、回访 A 的遗忘量及长期滚动。下一步先向可观测程度不同的两个传感器布局注入相同漂移；若在线辨识已恢复性能，保留为 08 的工程模块。[协议](task_12/protocol.json)

## Task 13. 物理安全、可信度、风险感知与一致性验证

**NO_GO · 已运行失效感知子方向。** 当前证据不支持把一个通用误差判别器作为独立主线。现有本地 GFM 专用判别器已给出难以超越的覆盖–误放组合，保留它作为工程基线。公开工作包括基于 HJ 的可达集、SafeDiffCon 的受约束控制、JEPA-Shield 的潜模型校准防护，以及神经算子的共形区间。不同方法保证的对象不同；领域覆盖比例、放行样本的条件错误率、闭环任务成功率需各自独立验证。[DeepReach](https://github.com/smlbansal/deepreach) · [SafeDiffCon](https://proceedings.mlr.press/v267/hu25t.html) · [JEPA-Shield](https://arxiv.org/abs/2611.29609) · [算子共形覆盖](https://arxiv.org/abs/2608.28515)

**实际应用与审计。** 输入为 11 个已知工况/指令，判断是否直接输出冻结代理预测，或调用数值 Calculator。full53 是仿真评分参考。四个越限门限为全窗最大通道 RMS 3.5%、事件窗口最大 RMS 5.2%、六路交流峰值偏差 6%、最低 DC 电压偏差 2 V。训练误差评分器时只读取冻结代理在留出验证轨迹的误差；用种子 41041 将 1000 个验证请求分为 500 拟合和 500 校准，另 1000 个原测试请求只评价。采用单一 DC 初压偏离量、岭回归、80 棵极端随机树、单侧分割共形上界，与全部放行、全部回退及原 GFM 判别器比较。选阈值只用校准集；枚举阈值满足经验目标不提供分布无关的条件风险保证。[冻结指标实现](../GFM-single-sr/v14_200khz_200ms/experiments/surrogate/audit_predictor.py) · [本轮配置](task_13/config.json) · [ID 划分](task_13/split.json)

|冻结测试集上的规则|放行数 / 1000|放行中越限|回退次数|执行回退后仍越限|
|---|---:|---:|---:|---:|
|全部放行|1000|50|0|50|
|全部回退|0|0|1000|0|
|既有 GFM 专用规则|835|0|165|0|
|单一 DC 分数，校准零误放|80|3|920|3|
|岭回归，校准零误放|623|2|377|2|
|树，校准零误放|173|0|827|0|
|树，校准目标 1%|841|4|159|4|
|树，校准目标 5%|997|49|3|49|
|树，单侧分割共形上界|926|12|74|12|

1% 配置比原规则多放行 6 条，代价是 4 条误放。5% 目标附近，全部放行本身就有 5% 错误率；在该工作点复杂模型的价值很低。共形上界对应标量最大归一误差，在校准/测试可交换的假设下关注边际覆盖，无法直接保证被接收子集的错误比例。已有规则过去获得 8000 条训练请求及完整验证集，本轮新评分器只拟合 500 条；这里比较的是已有服务是否值得替换，未建立同训练预算的算法优劣。[逐规则计数](task_13/result.json) · [逐请求回退结果](task_13/rows.csv)

**现场重算与局限。** 从六类动作各抽 12 个测试请求，实读 72 条七通道原始波形，重新执行冻结 Predictor，四项指标与归档的最大绝对差为 0。实际执行各候选路由和 Calculator，预热后随机化分支计时顺序。原策略平均 7.91 ms、P95 26.66 ms；5% 树平均 7.38 ms、P95 7.79 ms；单特征 5% 配置平均 2.94 ms，全部回退平均 26.33 ms。均为单核常驻请求，不含从磁盘读评分标签。既有规则的测试集过去反复用于版本回归，未知真实工况上的独立风险未测。即使把 835 个放行样本视为独立，零次事件的单侧 95% 二项上限也约 0.36%；历史暴露进一步限制外推。本地真实记录仅两条且存在重叠窗口，本轮没有用它们计算新置信区间。[重算 ID、误差和延迟](task_13/replay.json) · [本地历史回归说明](../GFM-single-sr/v14_200khz_200ms/experiments/surrogate/FINE_EVENT_REPORT.md)

**其余子方向协议审计，均为 NOT_RUN。**

|子方向|直接前序、仿真数据与最低成本对照|可能推翻主张的检验|
|---|---|---|
|动态安全边界|hj_reachability 数值 HJ、DeepReach；低维双积分器，先查表和插值，再小 MLP/PINN|核终端条件、符号与时间方向，双网格收敛；在同保守边界误差下比较时延|
|动作安全防护|SafeDiffCon、JEPA-Shield，Safety-Gymnasium 或 safe-control-gym，冻结单一虚拟策略；规则、CBF/MPC|同任务成功与进度下同时减少违规和误拦截；备份不可用或永久停止视为失败|
|可靠预测时域|PDE-Refiner、UQNO、留出轨迹误差与共形校准|整条轨迹首次越限时刻与点区间分别评分；同错误放行率比较节省的数值调用|
|物理一致性|PhysBench、PhyGenBench 是视觉补充；在已知 PDE 上加入独立制造的约束偏差及合法参数变化|换生成器、边界和分辨率后检查残差阈值与学习判据；满足约束仍可能预测错误|
|仿真压力测试|Adaptive Stress Testing、随机和分层抽样，仅记录无害仿真的数值失稳和约束偏差|固定求解预算比较可重复失稳数；估计自然频率要有独立抽样及适当权重|
|时空风险场|Occupancy Flow、AV2 Motion 与 Waymo Motion；先验证离线占据和运动，再用可交互数字环境给反事实事件标签|按原场景分组消除重叠窗泄漏，检查动作条件 Brier 和下游损失；离线占据无法确定换动作后的风险|

AV2 离线运动轨迹采用 CC BY-NC-SA 4.0；Waymo 包含 10 Hz 记录，从 20 s 源段切出重叠窗口，使用受非商业协议约束。PhyGenBench 的提示、生成视频和物理常识评分适合评视觉结果，不能充当连续场守恒真值。持续投入前最有信息价值的检验是冻结现有 GFM 规则，在将来独立生成且从未参与选模的工况上重新测覆盖、条件误放和时延。现阶段把可靠性评估留在具体世界模型的验证环节。[各子方向官方入口](task_13/sources.json) · [Argoverse 2](https://www.argoverse.org/av2.html) · [Waymo 数据协议](https://waymo.com/open/terms/) · [PhyGenBench](https://proceedings.mlr.press/v267/meng25c.html) · [本章数据审计](task_13/data.json)
