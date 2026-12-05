# Womo 证据审计

旧仓库 ../womo 的 HEAD 为 cb6939892f8328d34bfe6383e74c6d098300357d，初次检查 main 工作树干净。本项目从空目录开始。旧代码、数据、Git 索引均只读。没有复制旧实现。审计脚本校验提交后读取已跟踪 CSV；其复算粒度是发布的逐回合记录。高维模型和数字闭环的仿真、训练、控制均为本项目新运行。

| 结论 | 证据级别 | 核对位置和范围 |
|---|---|---|
| 目标 B 冻结先验 0.06177006，被动 0.00820910，一步主动 0.02153222，真机制参考 0.00608012 | VERIFIED，本次重算 | 每种方法 48 个独立回合。research_v4/task_02_information_for_control/test.csv 中 group=B 的 J 算术均值，method 分别为 prior_ce、passive、dual、oracle。冻结先验与 robust 是两个不同基线。results/womo_recomputed.json 记录原表哈希。 |
| 在这组任务中自然反馈足以改善行动，主动策略增加成本 | 旧实验支持的推断 | protocol.json 固定 6 个控制段、标量噪声和一次额外探测机会。policy.py 对离散机制及参数点解析传播后验。research_v4/REPORT.md 的配对区间和 transfer.csv 属于原作者实验。 |
| 库外增益可引起对错误候选族的高度确信 | VERIFIED，旧原始记录 | 库外增益 0.55 不在模型中。B 组被动法的 24 行终态 p0 最大约 5.21e−49。其中 17 行公布的 true_j=0，预测却几乎全部概率落在另一机制上。即使同名机制标签碰巧正确，整套动力学仍然缺项。 |
| 已知方程下经典局部响应很强 | 仓库报告及运行记录 | research_v4/task_01_amortized_response 的 protocol.json、test.csv、summary.csv 和 REPORT.md。第三轮 path_01/02 的控制目标范围比所有世界模型更窄；响应专用训练在第四轮标记 NOT_RUN。 |
| 早期 Task 08、12 为协议和资产工作 | VERIFIED，文件审计 | REPORT.md 对应章节、task_08、task_12 下的 protocol/data/sources.json。Task 08 读到真实速度分片，未训练稀疏状态估计器。Task 12 未验证持续适应。research_v2/REPORT.md 与 research_v3/REPORT.md 中的主动辨识或响应排序均有独立的任务定义。 |
| 高维稀疏场预测将受益于估参 | 本项目开始时 HYPOTHESIS | 旧证据只涉及可解析低维观测。本次研究以两个新 PDE、离线实测速度和独立数字闭环限定该推断。 |

历史真实分片为 cylinder/real 72，首条 9937.h5。本次完整实测分片 28、44 均重新验 SHA-256，速度工况 4687、6656。旧竞赛包两个 test_real 示例在其 README 中被标为合成，残缺压缩包不纳入。不能据此证明世界范围内这些工况从未被任何人用于开发。

## 本轮增量证据

数字控制实验证明，改变行动修正间隔能改变采样时序对平均代价的贡献。本轮控制器在两系统上的首个候选搜索完全相同，差异由同一后续任务中的可修正性检验；控制器为按场和增益估计规划的联合 EKF。历史状态和估计增益的结构假设限制了结论。旧 Womo 数字及早期四步控制的负结果保留在各自协议下。[前置协议](configs/extension/feedback.md) · [实际动作重放](results/extension/action_replay.json)

NASA 证据来自原始实测电压、电流和时钟。跨相位与静置方案读取同一条实际轨迹的不同历史点，两种方法预测同一个实际未来电压。直接源行核对涵盖 418,637 次合格转移，进一步的定时采样检验保留 240,477 次主要留出放电。新充电与换向检验在额外四个电芯上完成。当前证据未测量本征电阻真值或真实设备上的动作收益。[源数据身份](results/extension/battery_release.json) · [源行审计](results/extension/battery_source_replay.json) · [冻结快照重建](results/extension/frozen_replay.json)

## 审稿评估：显著性、创新性与录用前景

评估对象是论文版本 `1e06fc0`。以下补充统计使用该版本已经保存的逐回合记录。投稿估计假定沿用现有数据和科学主张、按目标场所正常整理，并指单次正式投稿。估计属于审稿判断，没有同类稿件的同行评分或经过校准的录用预测模型。

### 统计结论和实际大小

每个系统及求解器组合均有 768 个独立回合。两种测量时序和所有行动修正间隔共享同一回合，采样单位是完整回合。我对每个组合有放回地成对抽取 100,000 次，将每步修正的相对代价、单次承诺的相对代价、两种修正频率的代价差之差共 12 项一并作 Bonferroni 校正。每项取 99.5833% 的百分位区间，使该组区间的名义家族置信水平约为 95%。这是事后的稳健性检查，探索性实验与其他终点不在这个家族内。复算命令为 `python src/review_sensitivity.py`。[脚本](src/review_sensitivity.py) · [原冻结协议](configs/extension/feedback.md)

| 系统与真值 | 每步修正的变化与校正区间，% | 单次承诺 16 步的变化与校正区间，% | 两时序的代价差在 K=16 相对 K=1 的变化，绝对代价单位 |
|---|---:|---:|---:|
| Burgers，有限差分 | −0.21 [−0.72, +0.18] | −10.01 [−14.83, −5.92] | −0.0365 [−0.0570, −0.0206] |
| Burgers，Fourier | +0.24 [−0.11, +0.66] | −8.76 [−14.39, −4.52] | −0.0335 [−0.0577, −0.0171] |
| 反应扩散，有限差分 | +0.04 [−0.07, +0.15] | −2.94 [−3.63, −2.31] | −0.0108 [−0.0134, −0.0084] |
| 反应扩散，Fourier | +0.05 [−0.06, +0.16] | −2.90 [−3.61, −2.25] | −0.0104 [−0.0130, −0.0080] |

这解释了为何可以同时报告单次承诺下的平均收益，以及逐步修正时的实用等效。四组逐步修正都符合事前设定的 ±1% 标准，只有反应扩散的两个校正区间还落入 ±0.2%。17 个动作的四组承诺实验有约四成平局，中位数均为零。独立 65 动作实验的平均收益仍有 9.97% 和 2.61%。改动作一次的 K=8 实验只在 Burgers 上重复观测到收益。有限差分和 Fourier 的确认同时更换了观测序列，证据支持在两套设置下复现，无法单独估计求解器的贡献。[原配对统计](results/extension/feedback_summary.csv) · [网格敏感性](results/extension/action_grid_summary.csv)

实测电压的等电芯权重 RMSE 在室温由 38.07 降到 8.03 mV，在 40 °C 由 51.85 降到 14.40 mV，分别约降 79% 和 72%。每组八个电芯均改善，符号可交换假设下组内单侧精确概率均为 1/256。两组分别来自两个来源批次，批内相关限制这个概率的总体解释。240,478 个转移反映每个电芯有大量重复观测。对另外四个双向电芯，即使四个全同向，单侧符号检验的最小概率仍为 1/16。固定时钟、量化电流后方向仍一致，这也说明绝对误差改善的大小受采集方案影响。[逐电芯结果](results/extension/battery_cells.csv) · [时钟对照](results/extension/battery_clock_cells.csv)

### 可以主张的创新与最有分量的反对理由

- **可复验的实验增量。** 固定测点、访问次数、输入历史和估计器，测量同一历史对不同未来任务的价值。把未来任务换成同一控制目标时，还可以只改变允许修订动作的间隔。锁定估计增益后交互仍在，两个系统在仅允许一次中途修正时又产生不同结果。这给出了审稿人可以直接检验的适用边界。
- **已有前序覆盖了一般原理。** Hjalmarsson 已阐明反馈可降低闭环对特定频段模型误差的敏感性。决策导向实验设计已经直接优化下游决策。电池脉冲的压降与电流比及其对采样时间的依赖也有直接前序。频率条件、决策目标和本稿的离散修正间隔是不同操作量。本稿的独特性主要来自受控干预及其量化结果。建议在引言直接比较这些前序。[Hjalmarsson，Automatica 2005](https://www.sciencedirect.com/science/article/pii/S0005109804003346) · [面向决策的实验设计，NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/file/c59f05d7ab3638b138cc61f32e1a7cd1-Paper-Conference.pdf) · [GoBOED，2026 预印本](https://arxiv.org/abs/2605.26093) · [电芯测量时间尺度](https://pmc.ncbi.nlm.nih.gov/articles/PMC5758786/)
- **主要因果限制。** K=16 只能保持一个幅值，K=1 能生成分段动作序列。两者同时改变使用反馈和调整动作形状的机会。已有无新测量的消融仍有较小的交互，这限制了纯反馈解释。最有判别力的新对照是在初始时刻就允许选定完整分段序列，随后比较执行该序列、只用预测信念重规划、用新观测重规划。三者应匹配动作序列的表达能力及规划预算。[规划器](src/feedback.py) · [机制消融](configs/extension/mechanism.md)
- **学习与硬件的外推范围。** 单个斜率输入能改善同构 GRU，但它引入已知执行器结构，联合 EKF 在同批样本上仍有更低的预测误差。NASA 电芯数据验证了给定下一电流的单步电压预测。实际行动代价的证据来自两个一维数字系统，真实装置上的决策收益仍未知。

### 投稿判断

| 方向 | 当前证据下的主观单次录用机会 | 审稿判断及参照 |
|---|---:|---|
| L4DC 正式长文 | 30%–50% | 系统辨识、动力学学习、模型与控制的交叉正合议题。决定录用的主要分歧在于，定量边界能否让熟悉闭环鲁棒性的读者得到新认识。2022 年官方记录为 106/176，约 60.2%，属于较早届次。[会议议题](https://sites.google.com/usc.edu/l4dc2026/) · [主席序言](https://proceedings.mlr.press/v168/firoozi22a/firoozi22a.pdf) |
| NeurIPS Evaluations & Datasets | 10%–25% | 配对评价设计和重放资产符合评测方向，欠缺的是证明其他世界模型用该评测会得出何种不同结论。2024 年前身赛道总体为 25.3%。[官方评审标准](https://neurips.cc/Conferences/2026/EvaluationsDatasetsReviewerGuidelines) · [赛道主席回顾](https://blog.neurips.cc/2025/09/30/reflecting-on-the-2025-review-process-from-the-datasets-and-benchmarks-chairs/) |
| ICLR 主会 | 5%–15% | 机制结论可信，学习部分的优势目前局限于相对同构 GRU。一般学习原理和跨任务影响仍需更强证据。ICLR 2026 官方按有效投稿计为 27.4%。[程序主席复盘](https://blog.iclr.cc/2026/03/31/a-retrospective-on-the-iclr-2026-review-process/) |

优先考虑 L4DC。若还有一轮实验资源，优先回答“相同动作自由度下，新的传感器观测额外值多少”，其结果比增加同类训练种子更能改变这篇论文的科学定位。

## 2026-12-01 · 评测稿的最终证据范围

- **实测预测，VERIFIED。** 六个雷诺数上的校准先于测试选模锁定。针对 20 条翼型实测记录、14 个独立留出雷诺数，按绝对或相对读数收益选出的模型各自在全部条件上有更高隐藏速度 MSE。第二份独立下载和推理复现完整逐相位误差及选择。测量帧来自实验室 PIV，通过掩码模拟探针预算。[锁定选模](results/icml/foil_selection_lock.json) · [独立推理](results/icml/selection_reproduction.json)
- **工况决策，VERIFIED。** 早期稀疏校准可改变后来 25 毫秒的受迫圆柱选频损失。新的等时段检验显示两秒的最优频率和短时可不同。在另一组十个新菜单中，直接按选频代价与按场误差校准的决定逐一相同。每个候选频率都有自己的已采历史。实物中途切换的反事实与真实硬件闭环为 NOT_RUN。[首轮时域复验](results/icml/forcing_duration_audit.json) · [直接代价复验](results/icml/forcing_decision_loss_audit.json)
- **数字闭环，VERIFIED 与 FAILED。** 完整回合上，发布 GPPO 动作互换相对自身的代价变化落在预定 ±2% 界内，固定均值动作的区间跨越该界。三档黏度共用 12 个前缀指令，独立抽样单位为六对。发布 GPPO 的低代价可跨种子复现这一主张 FAILED。四对新训练全部在共同短时测试由 PPO 胜出，五对合并的绝对代价差与匹配反馈收益差区间均跨零。数字重放复现所有 23,040 个计分动作的原生代价和探针。[完整回合](results/icml/long_flow_contrasts.csv) · [跨种子对比](results/icml/policy_seed_contrasts.csv)
- **模拟归档的作用。** 修正版剪切流和 PlanetSWE 共八个既有模拟初值验证了面积权重及稀疏抽样恒等式，属于已暴露的案例。真实传感器布局变化的实施成本、唯一辨识物理参数及跨实验室外推仍缺少验证。[面积评分](results/icml/grid_area_checks.csv)

## 2026-12-01 校准排序与运行时域

从固定发布版本重新读取圆柱 240 段和流固耦合场 72 段原生速度，逐段核对 SHA-256。按帧重新计算 180 个圆柱校准及未来活动均值，最大绝对差为 1.25×10⁻¹⁶。主要新对比和所有预先封存的选择在复现包内。原生实验分频率记录，仅数值 Burgers 支持同状态切换。[原生数据核验](results/icml/transfer_audit.json) · [数字求解器排序核验](results/icml/switch_horizon_audit.json)

## 固定方向评分

- 两个原始加速度数据集用矩阵恒等式独立于测量分支枚举重算 135 项误差均值，最大绝对差 8.89×10⁻¹⁶。此项是项目内部独立实现。[核验](results/icml/imu_channel_verification.json)
- 三组流场枚举 15 种评分格点相位，主模型的等预算误差比为 1.0034、1.0310、1.0120。[结果](results/icml/three_direction_summary.csv)
- 真实节能、相对最强两方向对照的稳定平均优势、普适尾部改善和未来行动收益均未建立。

## 任意秩及四波束核验

140 个小规模完整协方差枚举与解析式的最大绝对差约 4×10⁻¹⁵。秩三半定规划对六个谱和六个噪声预算的结果与适用解析式吻合，包含解析上下界有间隙的单位谱。声学信号使用发布者焦点重建作目标，原生读出与自由配置读出分别计算。20 个测量单元中 7 个拥有完整窗口；均属一次实验。第二种实现独立拟合模型并计算 1,785 项误差。[数值验证](results/icml/spectrum_conic.csv) · [缺失情况](results/icml/acoustic_coverage.csv) · [独立实现](results/icml/acoustic_verification.json)

2026-12-05 核对了三个冻结的逐标量选模实验。当前窗口的 MAE 保证是逐种补全成立的定理。按真实未来标签解出的购买位置和模型只用于事后上界。未知工况的在线获益和真实设备的采集价格仍待检验。以 90% 代替判准胜者的预设 10% 读数改善，在三组均未见到。[实际买读数](paper/icml2027/audit_decision.tex) · [最优子集价格](paper/icml2027/audit_decision_proofs.tex)

稀疏读数能否识别未来有害的切换，由 35165f6 的预先锁定实验检验。冻结系数 af5ef5b 后，气象实测和两个新模拟集均未通过 1% 改善与正区间的预设条件。固定购买和模型后，三个档案的精确事后上界将“允许实现的改善”与“部署时能预判的改善”分开。18 个整数最优在逐窗完整方案上由第二个求解器核对，每个批次前缀的证据由直接计算所有预报折点的损失独立重建。[测试设计](configs/icml/switch_veto.md) · [主结果](paper/icml2027/switch_veto.tex) · [独立检查](src/switch_veto_check.py)

全档案选点确认使用独立于弃权研究的新轨迹与新年度。两个模拟中，等价支出下选点保证均超过 20%，相对最强同决策对照均超过五个百分点，两个后续 MSE 主对照区间均覆盖零。浮标实际当前纠错收益弱于旧排序，保留该失败边界。逐窗遮罩与动作可核验所有全档案保证；三个独立批次逐个比较全部尚可读位置的直接价值。[方案](configs/icml/archive_acquisition.md) · [完整结果](paper/icml2027/archive_acquisition.tex)

ACT5 native acquisition. Publisher bytes and prior exposure were checked against two pinned public repositories, with 16 distinguishability, 20 frequency and 11 other layout records. In the eight held-out distinguishability files, every packet at every arrival rules out a guaranteed tie or improvement for any switch, even granting its best possible readings. Every arrival also admits positive comparator gain when keeping the incumbent. These are statements about unrestricted unseen voltages conditional on issued forecasts. A physical model constraining the unseen targets could strengthen the guarantee. The separate frequency study saved 2,472 optional patterns in its four-pattern arm but only 1.54% of the total. Its constant-cancel baseline also happened to issue the same forecasts. The larger sixteen-pattern arm improved current and future errors but canceled no purchases. Neither of two external layouts met either intermediate-budget selective-acquisition gate. Frame windows come from shared recordings and the same device family. [Reconstructed decisions](results/icml/act5_acquisition_check.json) · [Protocols](configs/icml/act5_layout.md)

Sequential verification and finite witnesses. All 3,044 original ACT5 whole bookings were resolved by either a proof of invariance or two explicit feasible answers with different selected models. The later sequential policy was frozen before testing its cost on the same forecast menus and on a new earlier NOAA year. In 2009 all 9,793 arrivals were priced even when optional data or future labels were missing. The 32 source files yielded 21 stations with arrivals. Native pattern and hourly counts are retrospective acquisition costs. The station sampling intervals are descriptive, and the regressions used later training years. Direct updating, even on common data alone, outperformed selecting among issued weather forecasts. [NOAA verification](results/icml/forecast_suffix_weather_check.json) · [ACT5 verification](results/icml/forecast_suffix_check.json)

The 2008 order study independently reconstructs all 83,232 subset determinations, eight policy prices, and 2,304 small binary transcripts including ties. The hypothetical predecessor-timestamp charge changes total price while retaining the same validated replies. These are archive retrieval units. Financial cost and field latency remain unmeasured. [Audit](results/icml/forecast_order_check.json)

M4 retrospective official leaderboard: all 20 entrants, three standards, 100,000 series and 1,277,717 targets are included. Full scores match the publisher within its 3/4 decimal reporting precision. The submitted inputs contain 1,649 crossed interval endpoints; the original two-hinge formula handles them directly. Proof masks and dual bounds independently establish both 20-entrant minima. The expanded full leaderboard has a one-series bracket. The cost is the number of test panels released inside an adjudication service. Publisher download cost and alternative statistical decisions are different quantities. [Checks](results/icml/m4_verification_check.json)

The M4 5% claims distinguish finite-archive analytic risk bounds, repeated-seed costs, exact accurate-ledger expectations and conditional lower bounds. The checker releases only the paid prefix at four replayed stops and explicitly tests both branches on two fabricated incorrect outcome archives. No organizer supplied an actual per-series score ledger for this audit.

M3 uses pinned Mcomp 2.9 source R objects and the author's recomputation convention. Exactly two incomplete methods were excluded by the pre-score protocol. A log-distance form independently reconstructs the scores and submitted-forecast endpoint differences, evaluates both purchase lists and LP duals, and releases only the paid prefixes in the risk checks. The nomination probability diagnostic uses fresh random samples on the same archives. Underlying series across M competitions were not established to be mutually independent.
