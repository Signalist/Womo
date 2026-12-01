# 研究日志 · 2026-11-30 UTC

1. 指定目标目录为空，tunnel 指向用户持久化目录。目标内无符号链接、历史 README、AGENTS 或 Git。工作区 AGENT.md 要求先读 .sii/qzcli-obey。初始化独立本地 Git。源 Womo 仓库无修改。
2. PATH 的 qzcli 实为 0.1.0。明确定位 0.6.1，核对 auth/res/create/avail/status/logs/stop 帮助。默认已有身份检查出现 TLS/认证请求失败，项目隔离缓存找不到默认 OAuth。使用持久化官方凭据目录的 native status --check 返回刷新授权已过期；告知用户需要本人登录。直连无凭据平台页面返回 302，不能证明身份、配额或 6 级优先级。没有提交作业。GPU 端到端检查 BLOCKED。其余实验转到本地 CPU。
3. 从原始 CSV 复算 B 类 48 回合，确认被动反馈改善控制。原报告的低维解析机制并未给出高维预测证据。经典可观测性滤波、MHE 及目标导向辨识覆盖了最初设想的通用原则。决定固定估计器，操纵历史观测时序；从一个可解析的布局—动作混淆出发。
4. 构建两个独立的周期 PDE。时间、网格细化及 DOP853 检查。最初一个四子步 Burgers 单步最大误差 1.82e−4，未达到 1e−4 开发阈值；保留日志，八子步误差 4.52e−5。主试改为 128 点十二子步。开发粗网格 Burgers EKF 有非有限预测；保留 selection-unstable，落实训练集确定的有限幅值保护，重做全套验证，禁止剔除失败回合。确认集记录触发次数。初版质量检查在抽取 32 点后算质量漂移；纠正为真值积分全网格的质量检查。
5. 训练匹配预算的 GRU 及上下文 GRU，各系统各五种子。验证集选 EKF 过程噪声、参数随机游走、部分更新比例与局部窗口。32 回合 pilot 显示估参收益大、短期全场收益弱。冻结初试与独立复验。测试和确认均不选择种子或估计器。发布历程见 configs/protocol.md 及本地提交。
6. 两个正式集合均证实相位错开降低首次切换到持续命令前的增益误差。全程四步预测改善未跨两集合、两系统复现。对照有完整/部分/冻结更新、局部窗口、POD、插值和学习方法。真状态替换显示短时预测主要受状态误差限制。重排历史命令，或对齐首末测量组，排查传感器新近程度解释。
7. 另取 64 回合/系统，执行同一数字 MPC 的真实动作。未建立闭环代价优势。读取固定真实发布的 2 个实测、3 个模拟分片，直接核对坐标、工况和哈希。模拟 POD 的实测迁移输给廉价插值持续值，保留负结果。
8. 针对短时收益不确定这一事实，提出未来输入会放大或抵消增益误差。正式结果已暴露，故预先冻结新的 16 步主终点、等能量命令和两组新 ID。第二组采用独立 Fourier/RK4 真值程序。成功后用新的坐标交换回合检验收益究竟来自状态还是增益。另开独立 ID 对照高斯 HiP-RSSM 适配和真正变化的内生隐藏反应率。没有改动正式主试数据。
9. 导出冻结 Git 快照，在项目内的干净目录重算全部未来分支，与原逐回合 CSV 的 SHA-256 完全一致。独立数值实现与独立回合在本机执行，未进行外部团队盲复现。资源、失败边界和证据链见 README、claims.csv 和论文草稿。

10. 在完全独立的 85000 系列回合评估高斯状态与上下文适配器。另立仅可见 u 训练分支，在 92000 系列单独衡量隐藏位置 u，避免将从未监督的 v 作为有意义输出。四个训练设置共 40 个 CPU 训练运行。已封存参数、曲线、逐回合分数和资源统计。

## 从短期闭环负结果到固定时域的实测检验

1. 先用同一官方 qzcli 0.6.1 原生身份状态入口复查，刷新凭据过期；未创建 GPU 作业。本轮所有数值实验和训练均在 CPU 完成。
2. 原闭环每四步向前规划且每步可改动作。48 个新回合/系统的 pilot 后在 `b3c4caf` 冻结相同 16 步时域和修正间隔，正式与确认各 768 个新回合/系统。两套独立数值真值的每步等效与单次承诺门槛均达到；两次决定的跨系统门槛失败。结果出现后才用新的谱回合区分状态修正与重新学习增益，冻结于 `f424707`。积分器推导和无后续测量的对照同时保留。
3. 在 `c3734e8` 冻结 16 步的直接神经预测与单个先验斜率输入，训练 20 个模型。每个模型 90 轮、32 次更新/轮。本轮确认了相对同构 GRU 的预测收益，仍输给同批数据上的联合物理滤波器。
4. 选用 NASA PCoE Randomized Battery Usage 单一发布。八个开发电芯用于建立电压采样和测量时钟协议；`97eb991` 冻结后才计算室温、40 °C 两组共 16 个留出电芯。跨一次卸载的 10 ms 历史读取变化提高了 16/16 个电芯的下一秒电压预测。按电芯计数，公布批内配对重采样及逐电芯原始结果。按电流平方归一后，高低负载交互的方向不再统一。
5. 看过两组放电测试结果后，提出无需训练的响应比与三个系数的校准。仅在开发集的放电样本拟合。在 `c860b4d` 冻结最后四个双向电芯的检验，充电与换向两组的两类基线比较全部同向。在已看过的 16 个电芯上，简单公式的结果只作描述。另用固定采样时钟、量化电流及更晚的对照读数复验。测量变化的收益保留，绝对精度下降。
6. 控制动作重放与原代价最大误差 4.44×10⁻¹⁶。源 MAT 关键时钟、电压及电流逐行复核，全部静置读数的源电流为零。两次干净冻结快照导出从源码重建全部谱控制与室温、高温预测。谱控制 12,288 行除耗时外完全相同，实测预测 240,478 行一致。研究稿区分了独立数值实现、留出设备与跨团队复验。[证据账本](results/extension/evidence_audit.json)
7. 鉴于 17 个候选动作导致大量平局，在 `c5cbd2b` 冻结每系统另 384 个谱方法回合并对照 17 与 65 个候选。单次承诺条件下，细网格 Burgers 和反应扩散的平均代价分别降低 9.97% 和 2.61%，平局率降至 16.1% 和 20.1%。逐步可修正的区间仍在 ±1% 内。[逐回合](results/extension/action_grid.csv) · [区间](results/extension/action_grid_summary.csv)
8. 在新导出的 `94e935d` 从 NASA 原包重新提取、拟合、生成场、训练 20 个网络并评估。在干净副本上单独执行后冻结的 `c5cbd2b` 动作网格检验。20 个检查点、1,800 轮数值损失、25 项派生文件、所有正式动作代价与原运行一致。1 条 pilot 记录中的重跑决策耗时 125.64 ms，触发既定回退，保留差异。总计 60 个独立的模型/种子组合，含复现共 80 次训练，179,200 次梯度更新，训练进程日志的墙钟时间加和 5,263.83 秒，GPU 用量为零。[完整重跑清单](results/extension/full_replay.json)

## 2026-11-30 · ICML，配平动作空间

冻结提交 0166f41（完整动作序列）、f15cbb8（与部署命令匹配的神经模型）、a8680db（Wuppertal 分析）及 74b48bc（新回合打乱输入）。在 625 个相同的四段动作序列和相同剩余时域上，盲重规划与承诺执行在 13,824 对主试验中逐条一致。新读数可补偿物理模型的历史相位锁定；神经模型也利用反馈，但其代价对历史相位的依赖较弱。新输入顺序试验四组都削弱该交互。第二实验室的电压回归却出现反向 1.13 mV 的交互，训练中位阈值下所有留出事件同类，分类结论不可检验。按预先定义的合格规则保留所有可定位的物理设备，列出未分配的两条仪器通道。

新增十个神经训练、19,200 次优化更新，初次训练并行进程累计墙钟 333.55 秒。初次实验与清洁目录复验均使用本地 CPU，此阶段 GPU 工时为零。两份新增源归档和电芯表合计 805,989,709 字节，解压源记录约 10.69 GB。执行类、统计、原始配对记录、全部十组权重与曲线、来源核验和真实反例均列于 ICML 匿名附件。正式投稿日期、作者事项与会议政策见 paper/icml2027/submission_zh.md。

## 2026-11-30 · 观测值与校正运算

修订前在既有 FD 数据前 32 回合上检出零创新校正也能改动作，在八个开发电芯上检出电压交互对开发样本敏感。冻结 b38fa7b 后补全既有神经回合，并在 180000 与 182000 开始的两个新队列每个系统各确认 128 回合。把自预测读数替换为实际读数，八个校正区间均支持代价改善，点估计 5.15%–12.93%（用盲规划平均代价归一化）。同一新回合上的正负持续输入分支给出了历史响应的直接误差，补充了单看行动收益的解释。完整 512 回合分布显示，FD Burgers 收益尤其集中。

独立冻结 52a646f 后，使用 Gymnasium 1.1.1 的 Pendulum-v1 原生 reset、step 和奖励，另训练五个 32 单元 GRU。256 个自然初态、非周期独立历史指令和不变物理参数下，测量项为恒定动作基准的 1.04% 与 1.33%，无实测值的校正项为负。该测试更换了任务与架构，只迁移评测方法。Wuppertal 八个留一重拟合有三个改变交互方向，所有拟合仍保留跨卸载历史的预测优势。主稿撤回了稳定反转的解读。

本轮本地 CPU 初跑和干净导出各重规划 40,960 条轨迹，五个新权重哈希、300 行训练数值、6,144 条响应预测均复现。实测回归沿用已经校验来源的离线记录。结果见 results/icml/revision_clean_replay.json。

## 2026-11-30 · 同任务隔离零创新约束

冻结方案 a602e41、实现 e4b966a 后，两种观测器各训练五个种子。参数、训练与验证轨迹、样本顺序、初始化、优化器和每步计算全部配平。新摆锤回合 209000–209255 用两种布局、三个策略执行 15,360 次，计时回退为零。普通模型五个权重与早前的常规训练逐值相同。受约束模型与普通模型相比，实测读数相对自预测的收益减少 0.806 个原生代价单位（三项家族校正区间 −1.287 至 −0.430）。两者使用实测值的代价差 −0.018（−0.068 至 0.039）；两种布局之间的收益差对约束的响应也未分出。所比较的是施加约束并重新拟合的总效应。原 PDE 跨模型的先验差异仍然存在。

独立清洁导出重新生成训练轨迹，并复现十组权重与 600 行训练数值。独立重规划复现全部动作和代价，额外通过 Gymnasium 原生 reset/step 单独验算每条轨迹。预注册、原始记录、三项区间和逐种子分解随匿名附件公开给审稿人。本轮本地 CPU 使用 0 GPU·小时。

## 2026-11-30 · 稀疏流场读数与已发布的预测器、控制器

先冻结圆柱尾流、热对流和二维 Kolmogorov 流控制协议，各自提交为 a6edf5f、09a6512、3b9d910，再计算预设终点。伴随项目 womo-trans 的清单指向热对流公开训练样本。另有已评分的剪切流 v2.0、PlanetSWE 和自建双驱动 NS，本研究独立取官方留出热对流窗口。每个发布权重只干预部署输入。三组结果的统计单位分别是 20 个雷诺数、四个固定瑞利数内共 20 条初态轨迹、16 对扰动初态。原生实验全在 CPU 运行。

圆柱尾流的绝对读数收益与部署误差给出相反的模型选择，使用自身误差作分母的事后敏感性比较则未分出。热对流给出两种排序一致的边界情形。HydroGym 的 GPPO 在现场探针条件下代价更低，但尚无证据将这项优势归因于更大的动作－流场匹配收益。圆柱 DMD 自预测重启时快照矩阵的条件数中位数升高五个数量级，保留异常绝对误差并单列。只把数字流场中的原生回报用作控制证据。核查 Langland & Baker 和 Mole 等直接前序后，稿件将贡献放在公开模型的比较结论和不同参照下的决策后果。[当前中文评估](paper/icml2027/assessment_zh.md)

从空数据目录重新下载两套流体分片和公开权重，重新推理得到 720 行尾流和 180 行热对流记录。每个速度分量 RMSE 的最大差分别为 3.7×10⁻⁹、0。原生求解器重放 1,836 次计分决策，代价和探针逐次一致；公开 NumPy 和 Flax 两种权重表示输出的最大动作差为 1.53×10⁻⁷。[复验账本](results/icml/flow_reproduction.json)

## 2026-11-30 · 稀疏校准后的选择与归档流场复核

233ff4a 在新增实测评分前冻结翼型模型池、选模与重启规则、受迫圆柱工况选择，以及三档黏度的剩余完整回合。c5c2f8e 固定发布方另外四个种子的完整双配方独立重训。78a09f4 固定分片哈希、测试时钟和工况菜单。受迫圆柱校准选择先在 81117a4 提交，再执行晚时段的工况评分。公开 v2.0.1 分片内的实测时钟在两套新场景上均为 5 ms；翼型原始网格为 128×256，受迫圆柱发布数组为 64×128。本稿使用实际数组与作者模型所需的抽样倍率。完整 Arrow 分片分别核验两个场景中的原始速度与时钟。

伴随项目的剪切流 v2 和 PlanetSWE 各有四个已评分的公开测试初值。按 dbe76ec 固定的规则只读复用坐标、速度与三帧时钟。又从发布方 HDF5 单独重取坐标和速度，256 行相位误差和面积总量逐字节复现。球面上将格点等权代替面积赋权使隐藏网格 MSE 改变 −6.76% 至 +20.82%，平面一致。正确的随机相位面积估计在八个案例、两个固定预测器和全部保留相位上均复现目标，最大相对误差 4.45×10⁻¹⁶。此处的模拟场用于解释计量对象；不增加独立实测样本数。[原始误差和面积](results/icml/grid_area_phases.csv) · [评分核验](results/icml/grid_area_checks.csv)

受迫圆柱 6024eed 的晚时段屏幕用已锁定模型在已采样三种频率中选择最小横向速度平方。跨 10 个雷诺数、30 次菜单，按绝对误差选中的持续值为 27/30，按绝对和相对收益选中的纯仿真模型为 7/30，固定 0.5 Hz 为 19/30。因 25 ms 相比振动周期很短，先从元数据选出每档一个未评分的连续 420 帧时段，再于 3237a10 锁定频率选择，之后才提取每条记录的 400 帧未来横向速度。新时段 25 ms 的计数依次为 9/10、6/10、7/10。以完整两秒为代价时变为 6/10、5/10、8/10；两种选模的超额代价差区间跨零。额外检验与首轮复用同一批物理记录，以时段为独立留出，不额外增加雷诺数样本量。[新判决与区间](results/icml/forcing_duration_contrast.json)

直接按稀疏实测的选频代价选策略，是在看到首轮圆柱及第一轮时域结果后提出的同预算基线（81dc817）。其他九个雷诺数的早期校准窗口在八个折选持续值，两个折分别选实测训练、微调 DeepONet（7c8244e）。旧 30 个窗口中 25/30 选对。b463beb 在读取新速度前固定十个新菜单；Re 7125 在剔除既有窗口后只剩可评价 25 ms 的时段，登记这个元数据约束后保留十个短时与九个长时工况。0ffc60c 在打开新未来数据前封存全部 70 个选频结果。直接代价和绝对流场误差两种策略在这一批窗口逐个选频相同，25 ms 均为 10/10，对照增益 4/10、固定 0.5 Hz 7/10；2 秒分别 7/9、2/9、8/9。两者代价差精确为零是因动作相同，不能推出对未测工况等效。[逐例结果](results/icml/forcing_decision_loss_decisions.csv)

翼型在 dbcf26e 封存四种规则后，对 20 条测试记录的 40 个窗口全隐藏网格评分，按 14 个测试雷诺数等权聚合。绝对与相对读数收益各选择一份不同的权重，与稀疏更新误差所选微调 U-Net 对比，测试 MSE 比分别是 64.55 [48.10, 95.58]、5.82 [5.01, 7.53]，全部雷诺数同向；三个预指定的选模对比在同一族内校正。原生 MSE 极小的微调 U-Net 比持续值低 87.1%，也能从读数中进一步获得 4.72% 的自身均方误差改善。单独用标准库解析压缩逐相位表并按窗口、实测记录、雷诺数聚合，再独立抽取 60,000 组雷诺数，重算出相同的两个区间。

三档 Re 的同一 12 组激励取 96 个后续控制动作。216 条轨迹的 20,736 次原生决策覆盖原权重、动作互换和固定常数。发布 GPPO 的实际代价较 PPO 低 15.0%；GPPO 的移交动作代价变化区间 [−0.81%, 1.59%] 落在预定 ±2%，常数动作则平均增加 2.19% [0.81%, 4.18%]。后者的耗散罚项较小，但动作罚项较大。固定动作与当前流场有条件的动作序列在代价结构上有实质区别。[原生配对表](results/icml/native_control_table.tex)

四对原生训练全部执行 100 次更新，各 4,000 次环境转移，权重 SHA 与训练记录逐一吻合。五对种子的共同短时测试给出 GPPO 减 PPO 代价差 +0.0112 [−0.0401, 0.0503]；单独发布种子由 GPPO 胜出，四对新增种子全部由 PPO 胜出。新种子单独统计为 +0.0322 [0.0071, 0.0580]。这使训练配方普适优势的主张失败。稀疏流场选模仍为稿件中心。完整回合 20,736 次和新种子 2,304 次计分动作重放完全一致；翼型独立推理所有逐相位 RMSE 逐项相同。[训练记录](results/icml/policy_seed_training.csv) · [逐种子代价](results/icml/policy_seed_costs.csv) · [实测独立复算](results/icml/selection_reproduction.json)

## 2026-12-01 — Choosing a predictor and activating its readings

After the original experiments, froze a new calibration-only rank test and horizon-matched decisions before accessing 30 new cylinder frequency records (6f9c36b, decisions af6afdb), then transferred the warning to a previously unscored measured FSI geometry (13c3d5c, decisions 99d3462). Blind error predicts nearly all held-out pair orders. The bound abstains on the fine-tuned versus real-only DeepONet comparison and gets all issued orders right. Five-second recalibration does not improve the new operating choices. Sixty-four paired Burgers interventions reverse the short versus longer conclusion for sparse probe choices (decisions bdcfb0e). On the foil, re-selecting under independent condition resampling widens the percentage-gain risk ratio interval to 4.74–77.39. The best-model observation break-even interval spans zero. Moved policy checkpoint/train-seed comparisons into the appendices.

Re-downloaded the new operating and FSI recordings, native weights and code into an empty project. All 23 physical and numerical result files matched by SHA-256. Re-read 312 independent velocity ranges and recomputed all 180 cylinder activity values using a framewise reduction (maximum error 1.25e-16). Removed a creation timestamp from an appendix figure so full offline rebuilding can reproduce its PDF bytes.

## 固定单轴的标量预测评分

冻结三方向构造后检验新流场时段，随后冻结秩二完整边界和 HAPT 跨参与者方案。看到 HAPT 的双斜轴胜出后，仅用 HAPT 训练组封存迁移规则，测试 PAMAP2。三个主流场均未胜过较强的完整向量抽样。PAMAP2 主比值为 1.0014，参与者区间跨一。两个测试集上的最高 5% 误差窗口在主结果已知后分析，属探索性检验。

## 任意秩的达界条件与原生波束

在接触声学未来标签前固定阈值、谱族、档案来源、分段与等预算对照，Git 51a35cd；用前两段封存回归与概率，Git 8629d3e。后续从方差行范数和秩一子式证明充要条件，构造保持最小白噪声的高秩估计器，并对单个大奇异值和重复尾部给出完整权衡曲线。51 个全秩测试窗口有 44 个满足阈值。原始波束的强时间抽样对照获胜。其余七个谱的独立优化及自由测量能力下的经验比较列为次要分析。

## 2026-12-01 — Does an accurate audit help with later forecast choices?

The field archive contains instrument-coordinate ADV velocities and native Signature500 beam returns. Only the latter were used. Before reading beam values, b61276a fixed the day, cell, horizons, budgets and decision delay. Commit 403961b locked the six-hour fit and two-hour pilot; c16161d sealed scout probabilities before scoring later windows. All 96 ten-minute test blocks contributed. Native/time/full early audits led to 7.17%/5.34%/4.12% higher future MSE than pilot-fixed ridge. The future oracle could save at most 3.90%. This is a temporal transfer failure on one deployment day. The native source file occupies 464 MiB. The separately inspected ADV netCDF occupies 969 MiB and supplies no scientific result here. Work used local CPU. The official deployment record is https://doi.org/10.15473/1876584.

## 2026-12-01 — Exact arbitrary rank-three residual design

A scalar root and a nonnegative three-column factor give the optimum for any third-order spectrum, including the previous gap for nearly flat spectra. Compression and a constant-mass extension yield the same exact optimum in higher ranks when twice the first times fourth singular value is at most the rank-three optimum. The lower bound uses a positive dual witness for all three active edges. Diagonal completion itself has a direct prior (Klobouk and Varela 2017). Under protocol aca75a1, full covariance enumeration checked the physical samplers and the unrestricted orthant solver differed by at most 3.49e-9 over 94 spectra. An exploratory replay of the same 192 field scouts improved the guarantee in 55 yet produced essentially unchanged realized RMSE. Local CPU only; no new raw downloads.

## 2026-12-01 — Separately acquired scalar versus vector MRI on physical phantoms

Protocol 05854b4 preceded pixel inspection. Calibration b5da27b preceded held-out scoring. The public AS4DF data include seven through-plane scans per build and a separate volumetric scan resampled at those seven planes. After calibration on one build, the direct scalar gave 30/35 and 33/35 winner matches on the other two, below the pilot-fixed rule's 32 and 34. Mistake-weighted losses favored the direct reading on the compliant build but favored fixed persistence on the rigid build. A second implementation checked 140 held-out primary quantities with explicit eight-neighbour interpolation; it shared the DICOM decoder and source with the primary implementation. This provides measured normal-direction evidence; arbitrary optimized settings remain in silico. 20,100 DICOM members checked by CRC, 793 MiB retained, local CPU. Outcome counts and all three-dimensional comparisons are in mri_windows.csv.

A retrospective leading-axis comparison explicitly relaxes unbiasedness. The closed-form deterministic linear minimax MSE follows from completing the square and rank-one approximation. It is smaller on 46 of 70 held-out MRI contrasts at zero noise, although its realized score RMSE is markedly higher on both MRI phantoms. This secondary analysis uses the same previously scored windows. No general selection win is claimed.

A separate archive for coarctation phantoms (Stanford ms528wr9373; Nair et al., PMID 42282208) has three independently acquired scalar planes, two 4D processing pipelines and catheter pressures for eight conditions. Only metadata were checked here. The FlowP NPZ manifest specifies voxel axes and spacing but does not state the patient-space translation. A matched-plane comparison would need to verify that registration or obtain it from the acquisition records. The published pressure comparison is already public and its aggregate direction is known. None of these eight conditions enters the current paper's results.

## 2026-12-01 — Exact price of unbiasedness

Commit 436d572 locked an unrestricted rank-two program and a new MHEALTH test before opening those signals. In noiseless randomized linear verification the rank-two optimum with any mean is (p+q-hypot(p,q))^2; it is attained by three undirected axes, with an error moment equal to that coefficient times the symmetric-matrix projector. The unbiased optimum pq can be arbitrarily larger. A local conic implementation differs by at most 5.9e-11 on 25 normalized spectra (one optimal_inaccurate status); enumeration also checks 100 higher-rank extensions. Holding all HAPT forecasts and moments fixed on ten MHEALTH participants, RMSE ratios to unbiased minimax were 0.518 (new optimum), 0.288 (leading direction), and 0.857 (best scalar shrink of unbiased minimax in worst-case MSE). The three-setting optimum has a particularly simple comparison to the unbiased rule in the trace and traceless residual subspaces. Subject-level inference is conditional on the ten-person cohort. Fresh public archive size 75,567,983 bytes; CPU only.

## 2026-12-01 — Three-component biased minimax solution

After a twelve-spectrum exploratory SOC/orthant comparison, e55e2f5 locked the larger verification. For three positive singular values the noiseless optimum with possibly biased linear readouts is exactly the least t with ||u||^2<=t and three pair constraints s_i*s_j-s_j*u_i-s_i*u_j<=t/2. A positive-eigenvalue certificate gives the lower bound. A leaf-pair correction plus a three-column nonnegative moment factor implements the optimum. All seven candidate active subsets reduce to scalar quadratics. On 130 new protocol evaluations (including reused grid patterns) the unrestricted eight-orthant solver differed by at most 1.26e-10. Forty used the leaf correction; 3,000 additional random constructions had at most 6.11e-16 covariance mismatch. In the previously scored MRI windows the biased rule reduced worst-case MSE but had larger empirical score RMSE than unbiased minimax on both builds. Readout cost and these conditional claims do not establish clinical or future-decision improvement.

## 2026-12-01 — Independent panels and winner regret

Seals c9c9e69 and 47ec9a3 fixed the USC-HAD protocol and pilot before reading held-out signals. At rank two the exact minimax risk for a mean of n independent same-contrast window estimates is attained by a three-axis lottery. The relative cost of unbiasedness changes at n on the scale of the leading singular-value ratio. 30 moment programs agreed within 1.01e-10 in n times risk. A separate argument reduces arbitrary lists of known contrasts and independent designs to a simplex infimum of one-window risks. Nine two-window joint residual programs agreed with the scalar envelope within 5.25e-10.

The activity-and-length pilot on four donors compared three directional designs and same-budget complete-window triplets. On ten independent test participants it switched from leading-axis verification in 67 of 120 full panels. It reduced the score RMSE by 27.8%, while the deterministic leading direction chose the dense winner in every full panel. The prespecified change in expected regret was +9.93e-6 [0.49e-6, 23.52e-6] in squared acceleration. A second sampler with 65,536 draws gave +1.013e-5. The primary hypothesis of reduced wrong-winner regret failed. The results cover 15,949 windows and 10 participants. Source archive 44,583,390 bytes. All runs used CPU.

The complete-window baseline allows adaptive acquisition and nonlinear estimates. Its exact bound is the classical bounded finite-population result. Applying it at the same scalar budget gives a strict gap to the rank-two directional rule. A fair-sign prior also lower-bounds worst-case winner regret for complete windows, while Cantelli applied to the unbiased directional rule supplies an upper bound. At 64 windows, 32 full reads and singular values (1, .01), the complete-window regret lower bound is .01469 and the directional upper bound is .00625. This result concerns two defined acquisition classes and adversarially bounded residuals.

## 2026-12-01 — Real fixed-beam readout against an independent sonic target

Protocol f665b31 preceded velocity inspection. The predeclared training check found an east-component sign inconsistency in the sonic file metadata, fixed in 7b9f337 before any held-out scores. Commit eb9e20b sealed the ridge, seven-day decoder pilot and equal-budget comparator. The held-out pairing of real radial velocities at the lowest scan height with separate tower winds yields 110 windows and 96 equal-budget windows on 21 days. The one-beam rule, no-read correction and prespecified calibrated complete-window rule have regret 0.01975, 0.06542 and 0.02610. The test contrast is −0.00635 with paired interval [−0.01991,0.00547]. For the no-read comparison, a secondary paired interval is [−0.08758,−0.01252]. Post hoc retaining the raw physical full-vector reconstruction within the preexisting complete-window rules gives regret 0.01632 for the pilot-selected variant. The separate scorer reproduces the 110 source scores within 4.4e−12 and enumerates all daily triplet draws. The 91.3 m horizontal separation and 95 m versus 90.3 m heights prevent a co-sampled fluid-volume claim. Maximum recorded in-window tilt span 0.04 degrees. Complete-window allocation uses the day's archive of issued contrasts. The one-beam rule can operate on the current issued contrast, with common prior sonic history assumed. Local CPU only. Lidar source bytes 147,230,913, duplicated once by independent range retrieval with matching SHA256. Sonic files total 1,814,696 bytes.

## 2026-12-01 — Optimal joint allocation under a hard readout budget

Protocol a0007f6 fixes a common-spectrum adversarial residual task and a fixed total of nb scalar directions per lead across n windows. When the singular values are all equal, a closed form is exact for unrestricted joint choice of directions and linear decoders independent of the residuals. It covers all ranks, any integer average budget b, unbiasedness and arbitrary bias. The same hard budget can achieve lower worst variance by letting some windows take b+1 directions and others b-1. For b=1 and flat rank two, the unbiased reduction is 20% at n=2 and approaches 33%. Pairwise uncorrelated marks attain the lower bound for unequal rank-two spectra above the stated sufficient panel-length condition. Noise extension 4029070 uses the same allocations and reaches the lower noise coefficient. Checks include 95 moment linear programs, 90 noise scalar optimizations, five full enumerations of physical covariance (maximum discrepancy 5.44e-15), and projector moment simulations in dimensions 3, 4 and 7.

A retrospective policy on the already exposed Falkenberg days optimizes predicted score variance explained over subsets of actual recorded beams, using the original frozen fit. It preserves each day's exact budget and changes the acquisition allocation on 19 of 21 days. Predicted improvement was 14.8%, score RMSE rose from .09015 to .09524, and mean wrong-winner regret changed from .01975 to .01905. The comparison uses an issued-forecast archive and the absolute regret difference interval crosses zero. The independent no-read and complete-window comparisons remain as originally prespecified. No new field claim rests on this replay. Local CPU only.

## 2026-12-01 — Exact decision criterion under a specified joint law

The fixed minimum-posterior-variance schedule is Bayes-optimal for any loss depending on a Gaussian scalar gap and a declaration, even when acquisition can adapt to observed values under the same pathwise budget. In the proof, a virtual gap measurement equalizes the terminal posterior variance. Its posterior mean has the same joint law with the gap as the fixed variance-optimal experiment. This connects classical Gaussian information results to a wrong-winner decision for already issued forecasts. The moment-matched discrete mode example retains all first and second moments but has optimal fixed regret 1/6 versus adaptive regret 0. Numerical quadrature over the adaptive second query matched fixed optimum across 20 correlated Gaussian tests within 6.7e-16. Protocol 4da355b. The paper title now covers a shared budget of fixed within-window readouts.

## 2026-12-01 — Held-out generator power under controlled forcing

Protocol 0d00ac1 fixes the 18 member IDs and five held-out wind segments before inspecting power. Commit c2ebc1d seals the 600-example forecast fit and two-segment decoder/comparator choice. The incumbent is to acquire the four highest-utility full windows. Since all power channels are synchronized, full-window scores are measured directly. Twelve windows comprise a panel and all designs retain exactly 24 scalar averages. Ten test runs yield 120 panels and 1,440 measured windows. Variable allocation reduces RMSE from .03338 to .01892, with lower RMSE on each held-out segment. Primary regret is .000979 vs .001424 with paired difference -.000445 [−.001106,.000109]. At the next nonoverlapping panel the same choices give .01410 vs .01270, so current measurement gains do not convey an established transfer benefit. Independent reading/fit reproduces the 120 dense gaps to 6.2e−16; exact meet-in-the-middle enumeration verifies the first panel objective in every run. Downloaded 5,151,507,509 compressed bytes and retained 7,072,087,896 verified NetCDF bytes. Local CPU only.

The separate 2024 active-power-control transfer, locked under 409ae9c, reads 12 new source members, 9 curtailment and 3 yaw plus curtailment. The forecast, calibration and comparator stay frozen. Both control categories show lower score RMSE. Pooled score RMSE is .04794 vs .06211, current-panel regret .00105 vs .01003, and next-panel regret .04225 vs .04014. These 36 panels supply only one additional imposed trace. The transfer reads 1,091,478,317 compressed bytes and retains 1,288,744,080 verified NetCDF bytes.

## 2026-12-01 — When does an audit support the next forecast choice?

The preregistered NOAA comparison (06b5d7a, f8ab9cb) locks the two shared forecasts, three-of-six scout menus, decoder and pilot-selected comparator before access to any test archive. The 16 new sites contribute 21,766 complete episodes across 29 usable site-years and eight geographic groups. The two policies select readings before observing any of their values and use the same decoder. Changing the target from the audit score to the deployment score trims later regret from 0.0027283 to 0.0026492, a 2.90% change. The paired geographic interval is [−0.0001573, −0.0000233] with sign-enumeration reference p=0.03125. The latest three-value rule is lower at 0.0026253. The full six-read fitted decoder is 0.0026373, and the no-read choice is 0.0060872. The forecast is issued before the limited scout and its target begins afterward. The budget is emulated on archived measurements.

The geometric result gives a sharp interval for the deployment information retained by a score-oriented acquisition and an exact Gaussian sufficiency condition for compressing selected values to one score. The calibrated scalar summary retains 85.7% of the selected subset's explainable deployment variance in the model and incurs actual regret 0.0030281. The envelope meets both endpoints in 7,442 analytic constructions and has no violation in 16,000 random checks. A separate raw reader, least-squares fit and posterior covariance calculation match all 43,532 held-out subset selections and both dense score gaps across the 21,766 episodes. The independently reconstructed primary difference matches within 7.6e−19. CPU only.

## 2026-12-01 — Exact directional readout noise and the cost of two settings

The rank-two model now permits any positive definite sensor covariance, with errors uncorrelated across leads. Symmetrizing the entry covariance in the two left singular coordinates fixes its antisymmetric block through the rank-one identity. Removing the off-plane Schur complement preserves the determinant constraint and decreases both risks even with cross-plane noise coupling. A one-scalar optimization remains. Its exact optimizer is realized by applying the original three-setting design after right preconditioning by the square root of \(L^2I+2C_V\). Two settings need exactly twice the residual variance of three at any common noise budget. The minimum-residual endpoint pays the excess noise \(s_1s_2(\sqrt h-\sqrt\ell)^2\) when the two planar variances are unequal. The protocol, fixed at 34461ef, covers 48 raw-coordinate total risks, including 36 with off-plane noise coupling, and 48 frontier caps. The maximum scaled difference is 2.68e-8. The independent solver reports 25 optimal_inaccurate statuses, all retained. Physical atom enumeration checks both setting counts within numerical roundoff.

The separate static MILUV replay was fixed at 01fe120 and the pilot covariance and comparator sealed at 842f4d7. It retrieves only three 64 MiB compressed prefixes and repeats them with different range boundaries. A ROS1 type system independently decodes 24 timestamp/rate messages identically. Each of six instruments yields all 600 pilot and 600 test pairs. The exact mixed design lowers the held-out replay risk by 14.1–17.2% compared with the optimized two-setting rule. Against a pilot-selected three-setting endpoint, the median risk ratio is 0.99894, all six ratios are below one, and four within-sensor descriptive intervals are below one. The six instruments share one stationary recording. Covariance contraction verifies all measured noise averages against direct scalar projection. The experiment emulates the prescribed score contrast on measured short-time noise proxies and does not execute online acquisition. No GPU jobs.

## 2026-12-01 — Native readout coordination with a sharp variance guarantee

Two synchronized devices each keep one native acceleration axis for all three audit leads. Equal marginal probabilities keep the six-scalar score estimator exactly design-unbiased, even with a joint draw. The spectral norm of its centered, probability-normalized joint matrix gives both sharp pointwise variance ratios to independence. A single two-by-two mass transfer chosen on the pilot yields a closed feasible update and an exact 0.5 cap. Its same-window wrong-winner regret can change by at most the transferred probability times the absolute true gap. The method is an application of sample coordination to issued forecast contrasts with constrained reads.

Protocol 2e7ec45 precedes outcomes, and 9053517 seals 41,378 forecast-fit and 31,285 calibration windows. A timestamp-only audit found one 100-Hz training file, and the clock-based decimation rule was added before any holdout scoring. The external 18-person HAR70+ cohort supplies 35,051 windows, with score RMSE 0.102780 versus 0.103504, ratio 0.99301 [0.99087,0.99470]. The eight-person HARTH internal group has 24,476 windows, with ratio 0.98975 [0.98571,0.99177]. All 26 average MSEs fall, though variance rises on 37% and 45% of windows respectively by equal participant weights. A calibrated biased decoder wins the same-window selection metric on both cohorts and the two lotteries have very similar later loss. The hindsight oracle at fixed marginals and fixed decoder lowers RMSE by 2.19% (guarded single move) or 4.13% (all couplings) on the primary cohort. In this setting changing randomization alone has limited room. Separate parsing and direct squared-loss masked verification covers 11,819 windows from four participants. The maximum subject MSE discrepancy is 3.33e-16. Sixty independent transport linear programs confirm the unrestricted oracle within 2.0e-13 scaled error.

## 2026-12-01 — Exact joint decoder on unchanged native readouts

With a fixed mask law, the optimum covariance-weighted design-unbiased decoder is a single linear solve. The MSE gap is a weighted squared decoder difference. An operator-norm uncertainty ball about the calibrated moment is solved by adding its radius times the identity. For coordinate masks, inverse-probability weights minimize total coefficient variance and isotropic noise, and changing weights has an exact nonnegative trace price. For two independent groups with disjoint native choices, the maximum model-risk improvement is bounded by the square of the largest cross-group canonical correlation. This holds for every feasible decoder at the fixed mask law and is zero with no cross-group covariance.

Protocol ac67f56 and fit locks f822810 and 88f9d5c freeze the two tests. Weather has 14 usable new sites and 8,250 episodes across eight geographic groups, with two empty site-years reported. On the same six scalar draws, test audit RMSE improves from 0.0282546 to 0.0240514: ratio 0.85124 [0.83502,0.87016]. All eight group effects favor joint decoding. Later regret under a shared affine audit-based choice decreases from 0.0100620 to 0.0090889, paired difference −0.0009731 [−0.0011344,−0.0008238]. A direct conditional-linear later decoder at the same scalar count obtains 0.0042665. The mean worst-direction coefficient increases by a factor of 1.879. In the five-person motion holdout with 11,400 episodes, RMSE falls from 14.7275 to 14.5623, ratio 0.98878 [0.97318,0.99598]. Later regret rises from 1.1114 to 1.1251, and the worst-direction coefficient increases by a factor of 1.047. The regularized pilot cross-group canonical correlations are 0.895 and 0.549, respectively. The best conditional decoder remains a strong biased comparison. The evidence concerns design-unbiased score verification and a conditional downstream benefit.

Four raw sources (6,009 windows) use a second CSV/time parser and an explicit primal weighted least-squares decoder, with per-source maximum MSE discrepancy 9.4e-13. Sixty independent primal random mask problems and sixty cross-group checks validate the formulas. All fits and tests are on CPU.

A separate post-exposure check on the same weather episodes used the standardized magnitude of the first triplet to fit two covariance regimes and adapt the later axis. Regime-specific decoding with the old fixed schedule gives 0.004245 later regret, and switching the second axis gives 0.004249. This development result uses already exposed sites and supplies no held-out evidence of an adaptive advantage.
