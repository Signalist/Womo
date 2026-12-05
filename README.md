# 用稀疏传感器读数核验与选择预测

在 M4 与 M3 两场历史预测比赛上，同一套无需预先猜冠军的检验在 5% 误判风险下，平均读取 14.5% 和 45.6% 的序列找到冠军；要核验完整排名，两场都超过 99%。先导提名在 M4 把冠军成本进一步降到 8.1%，在 M3 却经常提错，导致成本升至 87.3%。M3 包含 22 个覆盖完整的点预测方法。每条序列的上下界可从参赛预测直接算出，两场共九个停止点从原始记录独立重放。[论文](paper/icml2027/manuscript.pdf) · [M3 核验](results/icml/m3_transfer_check.json) · [提名检验](results/icml/m3_nomination.json)

允许评估者在每个固定档案上承担最多 5% 的误判风险时，M4 冠军的平均核验量降到 8,063 条序列；相同先导样本与检验下，按预测跨度抽样需 9,999 条。完整排名在没有逐序列成绩表时仍需平均 99,662 条。若组织方预先封存逐序列成绩，表准确时核验全榜的期望成本为 9,210 条，同类审计的必要成本至少为 6,269 条。[论文](paper/icml2027/manuscript.pdf) · [配对比较](results/icml/m4_risk_discovery.json) · [错误成绩表核验](results/icml/m4_risk_check.json)

在 M4 区间预测赛全部 20 支参赛队、10 万条序列上，从已提交的预测和已核验的结果出发，保证判对冠军最少需要 85,583 条，保证整张名次表最少需要 97,904 条。仅验证冠亚军的最小成本为 75,583 条。第 2、3、13 名共同决定冠军的完整成本。压缩包中的购买清单与对偶权重可独立验证这些数字。[论文](paper/icml2027/manuscript.pdf) · [M4 成本核验](results/icml/m4_verification_check.json)

如果可以改读档顺序，同一项预测决定究竟还能省多少？在预先锁定的 2008 年浮标测试上，按时间读需 21,416 次，先读模型分歧最大的小时只需 18,253 次。若核验小时质量需另取相邻记录的时间戳，成本会改变：时间戳与整包同价时，即使知道每窗所有结果，也最多再省 209 次。[论文](paper/icml2027/manuscript.pdf) · [逐窗成本](results/icml/forecast_order_weather.json) · [价格曲线](results/icml/forecast_order_price.pdf)

当前主文研究何时可以停止核验。对绝对误差，只要最终选择能被任何实数读数组合改变，就存在每个标量都取某个模型预测值的反例。2009 年浮标 9,793 个窗口的同序最少读取量为 20,392 个可选小时包，在线规则实际读取 20,399 个，完整读取为 29,379 个。每个窗口的最终选择一致，计入公共历史后节省 11.46%。直接更新预报的后续误差更低。[论文](paper/icml2027/manuscript.pdf) · [独立核验](results/icml/forecast_suffix_weather_check.json)

电压读数可以在购买前排除。对给定模型和读数组，用该模型自己的预测代替整组读数，可算出任何回答能提供的最高保证。ACT5 留出的 744 个窗口里，在剩余电压自由取值时，每窗只买四个电流模式，任何回答都无法保证正纠错收益。另一批 20 条记录上，买前判据取消了 620 次中的 618 次，逐窗保留相同预测；计入完整公共历史，总采集量节省 1.54%。[正文](paper/icml2027/native_acquisition.tex) · [实测明细](results/icml/act5_screen.json)

每次只买一个标量，按它预计能把“无论剩余真值如何都能保证的纠错收益”提高多少来选位置。这个规则无需训练。在两批各 2,048 条新轨迹上，Burgers、反应扩散分别保证了**全档案**可纠收益的 27.34%、24.66%，三个同预算、同终局决策的对照中最高为 16.99%、10.65%。新规则分别达到了同预算事后最优可证份额的 68.9%、66.7%。2014 年浮标有 51,659 个可决策窗口，保证为 1.00%，事后最优也低于 3.82%。 [论文](paper/icml2027/manuscript.pdf) · [预设判据](configs/icml/archive_acquisition.md)

在每个决策批次保留至少 90% 的当前可纠误差时，哪些切换值得为后续预测而放弃？在已解决的窗口上，可以从同一批稀疏读数算出每次放弃切换的精确代价。随后用真实未来误差求最优组合，就得到任何遵守保证的选择器在该档案上的上限。两个新模拟集各有 2,048 条轨迹，Burgers 和反应扩散的上限分别为 1.413% 和 1.414%。部署时，Burgers 的未来 MSE 上升 0.679%，反应扩散下降 0.976%。2023 年浮标就算完全放开当前收益要求，后续改善也至多 0.076%。 [论文](paper/icml2027/manuscript.pdf) · [实验协议](configs/icml/switch_veto.md)

把所有到达的窗口都计入分母，部署时的选择在同一批读数上最多能保证全部当前收益的 0.493%、5.675%、4.224%。即使允许事后重新为每个窗口从三个模型里任选一个，可保证的份额也分别低于 0.520%、6.028%、4.538%。允许事后重选每一笔读数、保持每批预算，三组最高可保证份额分别位于 [3.10%, 3.11%)、[39.29%, 39.30%)、[36.93%, 36.94%)。浮标在这笔预算下空间有限，两个模拟系统的主要余地在于选取读数的位置。

用部分真值选择预报时，可以要求所选模型在所有可能的剩余真值下，至少找回相对初选模型可纠误差的 90%。两个模型时，这仍要求判准胜者。三个模型时，一次读取就可能满足要求，而判准胜者必须读完全部坐标。一般情况下找最便宜的证据集在三个模型时已是 NP 完全问题，但三模型的最优证据价格可以用线性规划和取整定位到相差至多一个标量。

在 2012 年 147 个合格测站的 62,897 个窗口和两类非线性系统各 1,024 条新轨迹上，同预算 90% 规则比整窗读取多找回 65.39%、33.66%、61.39% 的当前 MAE 收益。要求精确选对模型也能提前停止。相对此对照，放宽至 90% 只省 1.04%、1.38%、0.30% 的读数。后续 MSE 分别下降 0.18%、1.03%、0.61%，均未达到预设的 2% 门槛。 [论文](paper/icml2027/manuscript.pdf) · [冻结设计](configs/icml/decision_share.md) · [定理与算例](paper/icml2027/audit_decision_proofs.tex)

在同一笔预算下，若允许看到几个标量就停止读取，一个构造档案上的有效整窗审计认证半数最优收益的概率至多为 2.81%，逐标量审计每次都能认证至少 55.01%。在实测的 2024 年浮标档案上，同支出完成的阈值判断从 111 次增至 311 次。按同一二项推断，收益下界从 12.84% 升至 13.30%，实际找回的最优收益却由 20.29% 降至 17.97%。两个模拟流场的下界分别为 1.34% 和 1.25%。三组均未达到预先指定的实际应用门槛。 [同预算理论与结果](paper/icml2027/audit_scalar.tex) · [实验账本](results/icml/scalar_audit.json)

在 32 个新测站上，同预算最优只能选到全部可纠收益的 50.32%。按收益阈值抽查，把置信下界从 7.71% 提高到 12.68%，较预设 5 个百分点门槛差 0.04 个百分点。新流场还给出了与方法无关的限制。在同一预报候选和可见数据下，只修改很少的隐藏窗口就能让最优收益翻倍。对所有允许的隐藏结果都有效的任意自适应审计，在两份流场档案用 128 次读数认证一半最优收益的概率至多为 2.40% 和 2.94%。[新实验](results/icml/cutoff_audit.json) · [证明](paper/icml2027/audit_cutoff.tex) · [独立核验](results/icml/cutoff_audit_check.json)

把每个纠正按截断后的 MSE 降幅加权，最优对照改为同预算下最大的若干项收益之和。新方法给出有限总体置信下界，在未知总收益尺度时仍达到原有极小极大速率。三份后续档案中，实际找回了 59.13%、75.87%、75.37% 的加权收益，分别只能认证 42.72%、25.15%、43.87%。相同读数按纠错次数计算的下界为 52.93%、72.38%、71.61%。 [加权方法与两轮实验](paper/icml2027/audit_weighted.tex) · [确认数据](results/icml/severity_confirmation.json) · [独立复核](results/icml/severity_audit_check.json)

算法在读数过程中根据已经发现的错误数调整抽查量。在固定购买比例下，令 D 为同预算逐窗预知真值时能纠正的错误数。付费置信下界相对原推荐真实纠错比例的最坏期望差距，在每个增长的错误数尺度都达到 D 的负三分之一次方量级。2022 浮标、新剪切工况及 PlanetSWE 第三片段的联合 95% 下界为 54.52%、74.01%、72.35%，分别保留原推荐纠错数的 92.02%、94.93%、96.02%。 [锁定方案](configs/icml/sparse_reserve.md) · [独立复算](results/icml/sparse_reserve_check.json) · [论文](paper/icml2027/manuscript.pdf)

新前瞻实验在 Burgers 和反应扩散各 512 条独立轨迹上复用冻结的物理与学习模型。自适应核验名义上比同预算直接购买降低未来隐藏场 MSE 0.31% 和 0.85%，两组均未过预锁定的 5% 门槛。反应扩散上，校准集选出的固定联合 EKF 更准确。 [前瞻实验协议](configs/icml/forecast_followthrough.md) · [独立复算](results/icml/forecast_followthrough_check.json)

两组新增确认分开检验了“多读后重新选模型”和“多读后更新物理状态”。相对同一选择规则但不补读，按预期收益补读 512 组的 Burgers 未来 MSE 下降 3.54%，反应扩散变化约为零。另用 1,024 条新轨迹和同一批已购读数，联合 EKF 同化比重新选模在反应扩散上降低 11.13%，在 Burgers 上提高 3.19%。 [预期收益实验](results/icml/forecast_value.json) · [同一读数用法对照](results/icml/forecast_assimilation.json)

在固定同一批付费面板的后续检验中，按预测改动幅度限幅使 Burgers 四步隐藏场 MSE 比完整同化低 22.40%、比校准的定比例阻尼低 4.21%，反应扩散保持了完整同化精度。冻结阈值后切换观测节奏和十二步预测，Burgers 相比完整同化仍降低 11.70%。按当前状态变化幅度限幅的平均精度相近。 [四步确认](results/icml/forecast_update_cap.json) · [十二步迁移](results/icml/forecast_cap_transfer.json)

在实测 RealPDEBench 翼型流动的新时间窗上，已知的稀疏位置正确时，U-Net 完整更新比不补读低 5.08% MSE。施加人工坐标错位后，相对完整更新，预测限幅改善 0.46%，未达到锁定的 2% 门槛。逐窗事后最优凸混合也至多改善 1.12%，给出了这对候选预测的收益上限。 [实测实验](results/icml/foil_cap.json) · [逐窗复核](results/icml/foil_cap_check.json)

当前主稿研究同一批付费传感器读数能纠正多少选模错误，并能证明这一收益相对何种对照成立。正文给出保留原推荐收益的紧界、逐窗对照和付费置信下界，附录保留方案冻结顺序与失败检验。[论文](paper/icml2027/manuscript.pdf) · [复现包](paper/icml2027/supplement.zip)

先补读排名最靠前的一段，再从全部剩余窗口随机抽查。论文证明，在四分之一预算和足够多的可纠错误下，付费下界相对原推荐实际收益的最坏期望差距为预算的负三分之一次方量级。三个另行冻结的档案均通过主检验，付费下界为 61.25%、69.32%、59.07%，保留原推荐纠错数的 94.80%、98.92%、98.39%。浮标满足定理的错误密度条件，两个流场的错误更稀少。 [实验协议](configs/icml/ranked_reserve.md) · [对照与代价](results/icml/ranked_reserve.json) · [证明](paper/icml2027/audit_proofs.tex)

对照可以从全部窗口任挑相同数量时，2024 年浮标、公开剪切流、PlanetSWE 的付费纠错收益下界分别为 54.71%、44.51%、37.97%，全量复核后的实际比例是 64.88%、87.78%、70.31%。只有浮标通过预设门槛。剪切流的 180 个错误全在原推荐区，抽查区外 164 个位置均未发现错误，仍不足以证明区外没有大量漏检。两个模拟数据集均来自用户指出的外部研究目录，按原发布版本和数组哈希核对。 [协议](configs/icml/native_swap_audit.md) · [独立复验](results/icml/native_swap_check.json)

在 NOAA 浮标的两个预先锁定年度，按四帧后的预测分差把档案等分四组。预算只够补读四分之一的窗。每个高分差组抽查约 1%，其余读数全部用于最低分差组。仅凭买到的真值，2010 年和 2014 年实际纠正的错误数至少达到最佳整组的 96.94% 和 97.04%，两年联合置信度为 95%。完全不抽查时多纠正 62 和 66 个错误，但同口径只能保证 36.55% 和 36.76%。逐窗预知错误的更强对照下，实际纠错比例只有 65.77% 和 65.58%。2011、2013 和 2025 年用于发现抽查成本问题，未计入这两次确认。 [确认协议](configs/icml/native_realized_certificate.md) · [完整结果](results/icml/native_realized_certificate.json)

胸部加速度独立复现中，40 人的 87,461 个测试窗平均读 4.015 帧。训练、校准对象也需要服务时省 19.62%，但 15 人超预算，固定五帧为 0 人。相同每人读数下，相比原高斯和直接学习的超额损失仅低 1.90% [−0.21%, 3.84%] 和 0.16% [−1.65%, 1.71%]。如果预测拟合与校准是额外先导，净成本高 10.46%，即使总在第四帧停止也至少高 10.21%。本次冻结的主检验失败。 [协议](configs/icml/native_scale.md) · [结果](results/icml/native_scale.json)

此前的通道设计研究分析如何用同一批有限读数无偏核验多个已发布的向量预测。正文给出原生通道下的精确最坏风险、第三个预测何时使独立抽样成为唯一同时满足两项风险界的方案，以及放宽残差约束后的平方根收益。目标缺失时给出计数信息的最小长度。可配置方向和多窗口分析见附录。[英文稿](paper/icml2027/manuscript.pdf) · [中文判断](paper/icml2027/assessment_zh.md)

- Koya 手持手机留出检验用前四帧的一个马氏创新量更新未读分差方差。276 人上计入训练校准共省 15.79%，17 人超预算。同读数下，与原高斯及直接学习排序相比平均超额 MSE 低 9.44% 和 9.75%，低于 15% 效应门槛。只改高斯方差就保留了这项收益。[协议](configs/icml/native_innovation.md) · [结果](results/icml/native_innovation.json)
- PADS 在独立的 340 名被试上比较按整段剩余误差预算补读与全局排序。归一化批量规则计入全部训练和校准后省 21.66%，18 人超预算。高斯风险排序再少读 0.51%，但有 31 人超预算。同样的总读数下，直接汇总学习到的优先级排序取得更低的平均超额 MSE。归一化未过匹配对照门槛。[协议](configs/icml/native_batch.md) · [结果](results/icml/native_batch.json)
- KU-HAR 用四帧后的一次决定来确定是否全读。相同每人读数下，学习优先级的选模损失比高斯风险低 54.94%。预定校准的全流程节省 14.73%，49 名留出被试有 10 人超预算。更保守的事后秩复算将超预算降为 2 人，全流程节省为 13.93%。[协议](configs/icml/native_terminal.md) · [结果](results/icml/native_terminal.json)
- CAPTURE-24 先用完整历史窗口拟合买一帧的有符号 MSE 收益，再对独立被试校准。50 名新测试被试无人超预算，平均读 5.003 帧，比最省的匹配优先级基线少 16.54%，保留全读收益的 98.87%。计入校准后省 9.66%，低于整体门槛。只知分差均值和协方差时，独立窗口的最优最坏收益比例恰为可追加窗口比例。[协议](configs/icml/native_gain.md) · [结果](results/icml/native_gain.json)
- OxWalk 逐时读取允许每个窗口只追加一帧。按下一帧价值排序平均读 4.04 帧，比固定五帧少 19.11%，计入校准省 23.24%，但 3/21 名被试超预算，且读数优势未超过全剩余风险排序。相同每人帧数的真值分配诊断中 21 人均满足预算。[协议](configs/icml/native_value.md) · [结果](results/icml/native_value.json)
- 独立 PAAL 腕部加速度检验按整名被试的实际误差校准。逐时自适应保留 96.91% 的全读选模收益，计入校准省 11.66%，31 名被试无人超预算。匹配的固定五帧保留 98.21%、省 13.02%，当前自适应方案未通过主门槛。[协议](configs/icml/native_regret.md) · [结果](results/icml/native_regret.json)
- 独立 WISDM 手机加速度检验按被试冻结划分，每次整帧读三轴。计入完整校准后缓冲方案省 **1.37%**，比同路径单侧带省 0.41% [0.36%, 0.47%]，均未达到预设门槛。30 名测试被试中缓冲方案无早停错误，严格逐时方案有 8 名出现错误。全读选模比固定模型的 MSE 低 14.15%。[协议](configs/icml/native_wisdm.md) · [结果](results/icml/native_wisdm.json)
- 缓冲档案的目标域校准完整核验九个单位，计入这些单位后，天气、气敏板主检验分别省 **27.02%** 和 **28.24%** 的总标量请求，测试中分别有 1/55 和 0/21 个单位提前选错。均匀核验一半窗口要把核验分数的风险门槛减半，实际用 19 个单位且消耗更多校准读数。若校准是额外先导，同一方案在天气省 14.17%，气敏板多花 4.07%。[天气](results/icml/native_sparsecal_weather.json) · [气敏板](results/icml/native_sparsecal_physical.json) · [全划分复算](results/icml/native_sparsecal_diagnostics.json)
- 目标域重新校准把 2025 年天气同批 14 个测试站点的提前错误从 3 个站点降到 0，计入九个完整校准站点后只省 1.78% 读数。气敏板 18 工况对照在 22 个测试工况无观察到的错误，若校准工况也需交付则全流程省 6.17%，若为净额外先导则成本增加 70.28%。确定性最坏选错代价可精确求得，采用原档案宽范围时 6,445 个天气测试窗在两个容差下均需全读。[协议](configs/icml/native_recal.md) · [天气](results/icml/native_recal_weather.json) · [气敏板](results/icml/native_recal_physical.json)
- 严格逐时读取时，只有置信度刷新纪录的状态能首次触发停止。对任意允许的读数图，可用最小路径瓶颈找出所有可能首次停止的位置。按这个条件重算的错误阈值理论上不高于原阈值；两组迁移校准中数值相同。新 2025 年站点仅比全读省 7.57%，42 个站点年中 14 个提前选错。保留工况和独立气敏板测试省 4.57%，18 个工况无早停错误。两域未通过预设主门槛。[天气](results/icml/native_chrono_weather.json) · [气敏板](results/icml/native_chrono_physical.json)
- 逐步读取时，直接校准“选错时最高的置信度”。它在同一路径上最迟与同时分差带一起停止，并在完整核验单位可交换时控制任一窗口提前选错的概率。预锁定天气、气敏板实验相对同时分差带分别节省 10.78% 和 12.34% 读数，相对固定 18 读数节省 29.67% 和 38.33%。天气 8,067 窗有一次提前选错，气敏板 3,975 窗没有。两域通过主门槛。[协议](configs/icml/native_stop.md) · [天气](results/icml/native_stop_weather.json) · [气敏板](results/icml/native_stop_physical.json)
- KIT4 和独立的 Aalto 盐水槽实验先用三次注流拟合候选，再用三次核验注流选模型，另三次只用于检验预测。为保留注流直接优化抽样的方案在两套档案都没达到预设收益。互易割线模型在 38 个设置中最优 35 次。事后补充的同先导固定模型对照只需前三次注流，增加三次核验后两域预测均方误差的改善区间都跨零。[协议](configs/icml/native_eit.md) · [结果](results/icml/native_eit.json)
- 逐组读取时，在固定逆概率评分及逐目标相同均值和协方差的条件下，三组对无界输入无法自适应。若前两组的贡献落在同一有界分差方向，精确可行的响应对两组分差之差为仿射。平方损失构造在同一 1.25 倍上限下降低选错代价 12.5%。对 13,738 个新天气窗，实测相对同上限静态法改善 0.002%，不确定区间跨零。两项完整真值参照的差仅 0.013%。[方案](configs/icml/native_bounded.md) · [结果](results/icml/native_bounded_weather.json)
- 固定逆概率评分与每个目标的完整评分协方差时，首个读数不能在三组内按其值改变后续抽样，四组可以。同样六个标量、1.25 倍约束下，读取首值后调整的规则在 12,441 个新天气窗相对最强静态法降低选错代价 0.075%，气敏板 8,895 窗的点估计为 0.87%，区间跨零。两域均未达到主检验门槛。[协议](configs/icml/native_scout.md) · [天气](results/icml/native_scout_weather.json) · [气敏板](results/icml/native_scout_physical.json)
- 保持核验分数协方差时，充分有秩的选项上，最坏逐目标选错代价倍数恰好等于新旧掩码概率的最大比值。概率上限 1.25 在 11,217 个新天气窗口上把未约束法的最大理论倍数从 69.34 降到 1.25。直接优化相对同上限的插值法改善 0.210% [0.158%, 0.266%]，相对独立抽样改善 0.418% [0.308%, 0.529%]，未达到预定 0.50% 门槛。[冻结协议](configs/icml/native_risk.md) · [主结果](results/icml/native_risk_weather.json) · [数学核对](results/icml/native_risk_controls.json)
- 对于接收端事后指定的模型附加成本，一字节扩展造成的最坏校准超额代价恰好等于模型分数误差的最大差。按这个差分配比特，在 13,289 个天气窗和 8,895 个已评分气敏窗上比固定四加四位分别低 29.5% 和 22.4%，两域均未达到相对同预算自适应平方半径对照的预设门槛。气敏板超出量化范围的记录占 4.65%，贡献 93.5% 的该项代价。[协议](configs/icml/native_margin.md) · [天气](results/icml/native_margin_weather.json) · [气敏板](results/icml/native_margin_physical.json)
- 保留原有 20 字节审计帧，在末尾加一字节可用于接收端的后续选模。15,683 个新天气窗比最佳审计分差线性重建的选错代价低 10.4%，距六个原始读数的直接选择为 +0.52% [0.21%, 0.81%]，通过 ±2% 等效检验。在三块气敏板的 8,895 个已评分窗口复算，选错代价比仅审计分差低 27.8%，但未通过等效检验。若可替换整个格式，两源的六个原始值均能用 16 字节精确再生审计字段。[协议](configs/icml/native_report.md) · [天气](results/icml/native_report.json) · [气敏板](results/icml/native_report_physical.json) · [精确原始打包](results/icml/native_report_grid.json)
- 第 1–6 小时保留六个读数，第 6 小时后从已发布的三种预测中选一个用于第 7–9 小时。在 15,517 个新天气窗中，针对未来选择优化的抽样相对独立抽样降低后续选错代价 1.96% [1.29%, 2.72%]，相对在当前窗优化则低 0.77% [0.25%, 1.33%]，后者未达 1% 点估计门槛。实际未来 MSE 低 0.125%。抽样方案保持早期评分协方差。双评分对比保留了约 90.29% 的校准线性预测能量，完整预测的可恢复条件及选模反转半径见证明。[协议](configs/icml/native_delayed.md) · [结果](results/icml/native_delayed.json)
- 原先的平均代价规则在新增 17,417 个天气窗口和 780 个对置驱动电压窗口复验，等评分协方差下的当期选错代价分别低 2.18% [1.66%, 2.70%] 和 2.17% [0.71%, 3.78%]。最坏试点收益规则在两批均优于独立抽样，但输给同样试点配额的平均规则。论文给出试点误差扩张时还存在共同严格收益的精确阈值。[协议](configs/icml/native_consensus.md) · [天气](results/icml/native_consensus_weather.json) · [对置电极](results/icml/native_consensus_electrode.json)
- 保持三组抽样的全部单组和两组概率，可逐目标保持完整评分协方差和白噪声系数，同时改变根据评分选模型的代价。三组三选共有八个自由度。相同六读数下，预锁定天气检验在 27 个有效站点年、八个地区和 13,003 窗中把当期选错代价降低 2.07% [1.28%, 2.68%]。ScioSpec 的 1,088 个新窗结果接近零。同掩码有偏条件解码在两域的选错代价都更低。[协议](configs/icml/native_triplet.md) · [天气结果](results/icml/native_triplet.json) · [电压结果](results/icml/native_triplet_electrode.json)
- ScioSpec 的 900 个锁定窗口验证了同六读数、同边际下 9.73% 的评分 MSE 改善 [8.18%, 11.36%]。更强的事后独立对照逐组调整读数数目和局部解码，等精度预期字节由整帧补读的 61.34 降到 52.99，耦合为 52。固定六读数的独立联合解码可以进一步降低实测 MSE，白噪声系数平均增加 2.61%，最坏残差系数最多增加 61.5%。其固定独立抽样律在 251 窗的最优线性解码仍达不到耦合的校准 MSE。[强对照协议](configs/icml/native_budget.md) · [预算与噪声结果](results/icml/native_budget.json)
- 六次读数下，2025 年 NOAA 原回放新增允许重新优化边际的独立逆概率对照。认证耦合的评分 RMSE 低 5.67%，七地区配对重采样区间为 4.98%–6.51%。23 个站点的 8,953 个窗口中，耦合的校准 MSE 均低于全部正概率独立逆概率规则的最优值。该对照使用原留出结果复分析。[对照协议](configs/icml/native_product.md) · [计算结果](results/icml/native_product.json)
- 方差中性的信息下界已推广到任意基于可用性位图的编码。固定采样法，若逐目标方差不得高于完整计数的逆概率方案，18 个坐标读取六个仍至少需要 13 个标签。证明还给出两个不同总数混淆时无法避免的方差代价。实际打包 4,269 个归档窗口的额外状态元数据，带同样四字节帧头，完整计数为 2,673 字节、固定余数为 2,139 字节、前缀余数为 1,090 字节。最长字段仍为四位，所有 38,421 个掩码的得分逐位一致。[打包结果](results/icml/native_wire.json) · [证明](paper/icml2027/joint_decode_appendix.tex)
- 计数元数据的长度已有精确结论。任意读取 n 个坐标中的 b 个时，正可用数的编码恰好需要 ⌈n/b⌉ 个标签。若两组各有 r≥3 个原生通道、每通道 L 个值且每组固定读一个通道，则最少需要 2(r−1)L+1 个计数标签。当前 18 个坐标读六个，13 个余数标签用四位即可，直接发送总数需要五位。归档中的 38,421 个掩码逐一解码，评分完全一致。任意六坐标均匀读法的两位方案虽然能精确无偏，但在合成对照中，最佳计数分组的最坏方差仍是完整计数方案的 11.23 倍。[验证](results/icml/native_count_code.json) · [方差证书](results/icml/native_count_variance.json)
- 目标有缺失时，核验对象是可用读数上的平均评分。隐藏总数会导致不可消除的最坏设计偏差，在只能查询两个可选状态中的一个的构造上，最紧下界为 1/12。广播一个可用总数就能恢复无偏。七个空气站的归档中，66 个自然缺失窗口原已排除。相同六次读数尝试下，计数元数据比抽样分母的比率估计降低 RMSE 26.6%，事后时间块区间为 21.2%–29.3%。原认证法在这些缺失窗上的 RMSE 比为 1.004 [0.969, 1.024]。在固定逆概率权重下，若要求每一种可用模式都守住独立抽样的精确相对方差界，跨组协方差必须为零。[数据结果](results/icml/native_availability.json) · [定理](paper/icml2027/joint_decode_appendix.tex)
- 两个同步站点各保留六个读数，可互用读数作为修正基准，并对每个固定真实目标保持设计无偏。配对校验的理论区分了两站校正误差的交互项，给出白噪声代价和最坏方差约束。预先锁定的 2015–2016 年未用窗口回放覆盖三对站点、13 个同步时间块及 1,517 个完整配对窗口。相同读数下，两项配对风险相对原方案各最多增加 1%，28 天联合评分 RMSE 降低 1.62% [1.15%, 2.42%]，三个站点对、全部 13 个时间块的点估计均改善。放开约束得到 5.54% 的评分改善，但最坏方差最大增加 42.5%。[归档结果](results/icml/native_neighbors.json) · [独立复验](results/icml/native_neighbors_replay.json)
- 新北京空气质量实验使用七个未用于开发的实测站点，保留 13 个同步 28 天批次中的 4,045 个完整窗口。固定六读数、1% 方差额度和最低白噪声系数时，认证抽样的 28 天联合评分 RMSE 比独立方案低 2.81% [1.63%, 4.11%]，比闭式近似低 1.79% [1.00%, 2.67%]。同掩码有偏条件估计在单天更准。28 天时其 64% 的 MSE 来自累积偏差，认证方案的 RMSE 比为 0.913 [0.825, 1.082]，预设主检验仍未确定优劣。直接预测后续分差的选择代价降低 1.08%，当期评分映射到后续的区间跨零。[空气质量结果](results/icml/native_air.json) · [原始批次复验](results/icml/native_air_replay.json)
- 固定六个读数、相同边际概率和最低白噪声放大时，有限方差额度的最优协同可化为四变量线性规划与谱约束。新 2025 年天气留出有 23 个站点、七个地区、8,953 窗。相同 1% 方差额度下，认证方案对闭式近似降低联合评分 RMSE 3.76% [3.44%, 4.14%]，对独立抽样降低 5.63% [4.91%, 6.47%]。逐窗校准目标的相对上下界差小于 10⁻⁵。三块已评分传感器板的三模型复盘对闭式近似降低 RMSE 4.97% [3.78%, 6.68%]。天气的当期评分到后续选模规则受益，实体板上同类后续结果的区间跨零。两域中，直接预测后续分差仍优于把当期评分用于后续选择。[天气主结果](results/icml/native_exchange_weather.json) · [实体板回放](results/icml/native_exchange_physical.json)
- 当独立采样是同时达到最坏残差方差与最低白噪声放大的唯一方案时，允许最坏残差方差增加一个小额度，最优校准 MSE 收益按额度的平方根恢复。闭式步骤保留原来的边际概率、读数权重、白噪声系数和六个读数。在 25 个未用过的 NOAA 站点、七个地区，预先指定的 1% 方差额度下，联合评分 RMSE 降低 2.08% [1.38%, 3.14%]，当期选错代价降低 3.28%。0.01% 额度已得到 2.04% [1.33%, 3.08%] 的 RMSE 改善。两个站点共 1,102 个窗口从原始记录独立复算。[主结果](results/icml/native_slack.json) · [证明](paper/icml2027/joint_decode_appendix.tex)
- 两组固定原生通道下，共用读数核验多模型。固定边际时，若最坏方向在第一组且唯一、第二组各通道对评分差满列秩，同时守住最坏残差方差与最低白噪声放大的联合采样自由度可精确计算。第三个预测可将自由度降为零。21 个新 NOAA 站点、八个地区的留出回放中，六读数固定法保持最坏残差界，联合评分 RMSE 降低 3.63% [2.76%, 5.08%]，白噪声系数增加 15.4%。当期选错代价降低 2.85%，同掩码有偏规则的代价更低。两站点原始记录的 1,219 个窗口独立复算吻合。[证明](paper/icml2027/joint_decode_appendix.tex) · [冻结结果](results/icml/native_menu.json) · [独立复算](results/icml/native_menu_replay.json)
- 方向噪声协方差已知时，秩二对比可用一个右预条件变换达到精确极小极大风险。等噪声预算下，两种候选方向的最坏残差方差是三种的两倍。六台惯性单元留出噪声回放中，三方向比最优两方向混合风险低 14.1%–17.2%，相对校准选出的三方向端点中位改善 0.11%。[证明](paper/icml2027/directional_noise_appendix.tex) · [留出回放](results/icml/miluv_directional_noise.json)
- 固定原生通道且各组选轴两两独立时，逆概率加权达到所有设计无偏估计器的最坏残差方差下界。新定理刻画在该下界处何时仍能降低线性解码的校准风险。24 个全新 NOAA 站点上，相同六个读数的 RMSE 降低 4.2%（地区重采样区间 3.5%–5.0%），每窗最坏残差方差保持在下界。白读数噪声仍有代价，有偏的直接未来预测有更低选错代价。[定理与证明](paper/icml2027/joint_decode_appendix.tex) · [主检验](results/icml/spectral_guard.json) · [独立复算](results/icml/spectral_guard_replay.json)
- 无噪声且每组仅保留一个原生通道时，独立抽样能达到顺序自适应和非线性无偏解码的同一最坏风险下界。一个解析族在该界处给出任意大的平均风险相对改善。两批已打开的天气数据中，实测顺序规则的误差仍高于固定协同抽样。[定理与证明](paper/icml2027/joint_decode_appendix.tex) · [天气回放](results/icml/native_adaptive_weather.json)
- 组间独立高斯噪声下，若边际读数概率对所有信号固定，顺序采集的最坏总 MSE 由精确残差项和噪声项相加，达到该界的无偏解码只能是逆概率加权。若仅固定零残差边际，两组顺序采集有精确的严格改进判据与全域反例。[证明](paper/icml2027/joint_decode_appendix.tex) · [合成核验](results/icml/native_gaussian.json)
- 固定相同原生通道边际概率与六标量预算时，协同抽样可同时守住最坏残差方差和最低白噪声系数。三块独立留出的实体传感器板上，8,895 窗的评分 RMSE 降低 7.8%（按 40 个工况重采样区间 6.0%–9.5%），三块均改善。[冻结检验](results/icml/twin_native_noise.json) · [独立复算](results/icml/twin_native_noise_replay.json)
- 固定协同的未知跨组噪声有精确的鲁棒半径。六条静止陀螺留出扰动回放在预设幅度下保留 7.7% 的中位评分 RMSE 收益，事后放大至扰动 MSE 等于清洁信号评分 MSE 时为 3.85%。[主检验](results/icml/native_colored.json) · [复盘](results/icml/native_colored_balance.json)
- 36 个液压台留出设置共 5,990 窗，沿用逐窗最坏方差保证，平均评分未改善。固定原生通道边际概率和逆概率权重也可通过协同抽样改善校准风险，保持最低白噪声系数。已打开的天气记录上探索性 RMSE 降低 3.5%。[液压台留出](results/icml/hydraulic_guard.json) · [联合抽样定理](paper/icml2027/joint_decode_appendix.tex) · [探索结果](results/icml/native_noise.json)
- 两台同步原生传感器各固定一个轴时，保持相同边际选轴概率并调整一次联合抽样，可保留无偏性和精确方差上限。外部 HAR70+ 的评分 RMSE 降低 0.70%，内部 HARTH 降低 1.02%，两批共 26 位留出参与者的平均 MSE 均降低。后续选模代价几乎相同。[证明](paper/icml2027/native_pair_appendix.tex) · [留出结果](results/icml/native_pair_results.json)
- 去掉无偏约束后，秩二预测差的无噪声最坏均方误差从 pq 降至 (p+q−√(p²+q²))²。三分量场允许偏差时，三个配对约束给出精确最优风险和抽样方案。MHEALTH 十位留出参与者上，新规则相对无偏方案的评分 RMSE 比为 0.518，固定第一主方向为 0.288。[队列结果](results/icml/bias_summary.csv) · [证明](paper/icml2027/rank_two_appendix.tex)
- 多窗口无偏代价由窗口数与预测差的奇异值比共同决定。USC-HAD 十名留出参与者上，校准切换使平均分差估计 RMSE 降 28%，固定第一主方向已选对全部 120 组赢家。[多窗口证明](paper/icml2027/panel_appendix.tex) · [选模结果](results/icml/panel_primary.json)
- 总读数严格固定时，允许少部分窗口交换读取方向可降低最坏评分误差。等奇异值秩二的无偏最坏均方误差降 20% 到接近 33%，且构造同时达到独立白噪声项的下界。现场重新分配的事后回放尚未显示明确的选模收益。[证明](paper/icml2027/mixed_budget_appendix.tex) · [现场回放](results/icml/falkenberg_allocation.json)
- 三台缩比风机的五条留出来流轨迹上，可变分配相对预先选定的等预算整窗方案降低分差 RMSE 43%。选错代价点估计降低 31%，区间跨零，收益也没有延续到下一组预测。[风洞协议](configs/icml/turbine_power.md) · [结果](results/icml/turbine_primary.json)
- NOAA 16 个留出站点上，按未来分差分配三个读数比事前选定的同期评分规则降低 2.9% 的后续选错代价。固定读取最新三个值仍最低。给出当期评分保留未来决策信息的精确条件。[理论](paper/icml2027/deployment_appendix.tex) · [试验结果](results/icml/ndbc_deployment.json)
- Falkenberg 的 21 个留出日使用实采固定激光波束和独立超声风速计。单束减少相对无读数基线的选错损失，等预算整窗对比尚无明确收益。[冻结规则](configs/icml/falkenberg.md) · [主检验](results/icml/falkenberg_primary.json)
- 实验室四波束数据上，51 个秩三留出窗口中有 44 个满足判据；在同一个固定原生波束上连续读数的平均评分误差为等预算隔时读取完整波束的 1.89 倍。[结果](results/icml/acoustic_summary.csv)
- 斯坦福主动脉仿体的独立单方向 MRI 扫描在两个留出模型上分别复现三维参考评分的 30/35、33/35 个胜者，始终使用校准模型可分别达到 32/35、34/35。按错误代价比较时两个仿体方向相反。[逐模型结果](results/icml/mri_summary.csv) · [事前方案](configs/icml/mri_planes.md)
- 库克湾海底仪器一天的 96 个时间块中，即使完整知道早先两次预测的胜负，五分钟后按此选模的误差仍比校准期固定的岭回归高 4.12%。等预算隔时读四束与固定读一束分别高 5.34% 与 7.17%。[全部结果](results/icml/cook_summary.csv) · [预先锁定的设计](configs/icml/cook_decision.md)
- HAPT 的校准方法相对原生轴抽样的误差比为 0.669；在独立 PAMAP2 上与较强双方向基线的比为 1.0014。三个流场的主比较都未显示平均误差优势。[穿戴设备](results/icml/imu_transfer_summary.csv) · [流场](results/icml/three_direction_summary.csv)
- 运行 bash configs/icml/channel_analysis.sh stats 可重建主要统计与图。panel、acoustic 和 falkenberg 分别从 USC-HAD、声学和激光雷达原始数据复算。optimize 核验秩三和多窗口的数学构造。逐组重建见运行说明。[复算说明](configs/icml/reviewer.txt) · [复现包](paper/icml2027/supplement.zip)

## 早期流场选模与控制研究记录

**ICML 2027 评测稿。** 在翼型的 14 个留出雷诺数上，按相对读数收益选模，隐藏速度 MSE 是按更新后误差选模的 5.82 倍。只按盲预测误差也会选中微调 U-Net；增加读数对这个模型的平均改善为 0.35%，校准和测试雷诺数同时重采样的区间跨零。[论文](paper/icml2027/manuscript.pdf) · [中文自审](paper/icml2027/assessment_zh.md) · [复现包](paper/icml2027/supplement.zip)

- 新的受迫圆柱频率记录和双圆柱流固耦合记录提供了前瞻排序检验。由校准误差和预测更新幅度给出的界限分别作出 50/60 与 20/24 个判断，全部正确；全部直接按盲误差判断分别正确 59/60 和 24/24。[受迫圆柱](results/icml/new_menu_rank_counts.csv) · [流固耦合](results/icml/fsi_rank_counts.csv)
- 在 30 条新频率记录上，五秒和 25 毫秒目标校准出的规则十次选择了同一动作。五秒平均超额活动为 8.94%，固定低频为 0.89%。同一初态真正切换命令的对照在数值 Burgers 中完成。实测与数字结果分别报告。[实测时域](results/icml/new_menu_means.csv) · [数字干预](results/icml/switch_horizon_audit.json)
- 附录保留静止圆柱、热对流、HydroGym 五对种子及早期数字对照。伴随项目的 PlanetSWE 与剪切流用于核对面积权重。[原始相位数据](results/icml/grid_area_phases.csv)

从项目根目录运行 `bash configs/icml/reproduce.sh flow-stats` 可离线重建统计。使用 `transfer` 重取新增的发布方记录并复验；`quick` 同时执行附录的离线复算。[评审者说明](configs/icml/reviewer.txt) · [评审稿信息](paper/icml2027/submission_zh.md)

## 前期研究

同样的历史读数预算下，让同一测点跨过一次已知输入变化，可以更准确地估计系统对输入的响应。这个差别在持续命令的预测中明显，在每一步都能改动作时对平均控制代价很小。两个温度组的实测电芯也呈现出次序效应。7 页英文论文给出方法、独立复验、失败边界和数据出处。[英文论文 PDF](paper/observation_timing.pdf) · [中文研究稿](paper.md)

| 配对干预 | 观测到的结果 |
|---|---|
| 两套求解器，各系统各 768 个新回合。规划器一次固定执行 16 步 | Burgers 的平均实际代价降低 8.76%–10.01%，反应扩散降低 2.90%–2.94%。允许逐步改动作时，四个 95% 区间均落在预设 ±1% 内。[逐回合效应](results/extension/feedback_summary.csv) |
| 16 个留出电芯，两次电压读数中移动一次。室温与 40 °C 分开评估 | 两种候选采样时刻相差中位数 10 ms，下一秒电压 RMSE 分别由 38.07 降至 8.03 mV、由 51.85 降至 14.40 mV。16/16 个电芯改善。[电芯结果](results/extension/battery_cells.csv) |
| 转至另外 4 个充放电双向电芯。三系数读出仅用放电开发集拟合 | 在新输入为充电的 69,997 个事件上，匹配模型由 52.64 降至 36.35 mV。直接用未拟合的电流比换算得到 30.85 mV。[逐电芯及方向结果](results/extension/load_cells.csv) |
| 同一 GRU 译码器增加一项由可见历史计算的斜率，20 个新训练运行 | 两系统、两套真值的持续命令预测均优于普通 GRU。已调联合 EKF 的隐藏场 MSE 仍最低。[五种子配对表](results/extension/long_summary.csv) |

**研究状态**　机制与基准论文已可供审阅。电芯证据来自 NASA 公开记录的离线预测，执行代价来自数字系统。独立回合、数值实现与冻结快照的干净重放均在本项目内完成。跨实验室复验和实机行动尚待检验。

## 复现前期论文

Python 3.12，数值环境见 [环境锁定](configs/environment.lock)。在项目根目录运行以下命令可离线从逐回合和逐事件记录重算表图，验证签名数据迁移、因果接口、动作重放账本、逐设备统计和训练检查点。

```bash
bash configs/extension/reproduce.sh quick
```

从干净导出重新训练、提取原始 MAT、执行控制并统计的入口如下。程序复用已冻结的粗网格模型与控制器配置。完整流程校验 NASA 源包哈希，下载约 0.99 GiB，需要源数据时才联网。运行产生的计时字段与机器负载有关，超过 100 ms 会执行协议规定的回退动作。重排正文可运行 `bash configs/extension/reproduce.sh paper`。

```bash
source env.sh
mkdir -p cache
fresh_dir=$(mktemp -d "$PWD/cache/extension-reproduction.XXXXXX")
git archive HEAD | tar -x -C "$fresh_dir"
(cd "$fresh_dir" && bash configs/extension/reproduce.sh full)
```

[逐项主张索引](claims.csv) · [新增冻结协议](configs/extension) · [源码](src) · [20 个模型与曲线](results/extension/training.tar.gz) · [冻结重放核对](results/extension/frozen_replay.json) · [本轮自审](results/extension/evidence_audit.json) · [完整重训练核对](results/extension/full_replay.json) · [主实验资源账本](results/extension/resources.json)

完整重跑得到相同的 20 个权重文件哈希、逐轮损失和 25 个派生文件。两组正式控制、机制消融以及独立的细网格对照均复现每条代价。探索用的 768 条 pilot 执行中 1 条在重跑时触发 100 ms 回退，导致该条代价改变。正式推断不使用 pilot。截至该轮扩展已完成 60 个不同的神经模型训练配置与种子组合，计入重复训练为 80 次、179,200 次权重更新、0 GPU·小时。[重跑记录与差异行](results/extension/full_replay.json)

## 早期试验与原始负结果

| 查阅内容 | 入口 |
|---|---|
| 研究问题、对照、主表及失败边界 | [论文草稿](paper.md) · [主图](results/history_future.pdf) |
| 研究过程与前序 | [研究日志](research_log.md) · [Womo 审计](evidence_audit.md) · [相关工作矩阵](related_work_matrix.md) |
| 从主张追到原始记录 | [主张索引](claims.csv) · [逐回合及运行哈希](results/run_manifest.json) · [原始评测归档](results/raw) |
| 协议与数据 | [主试冻结](configs/protocol.md) · [未来命令独立确认](configs/branch-protocol.md) · [新增对照](configs/additional.md) · [数据清单](results/data_manifest.json) |
| 训练、模型与资源 | [训练记录和检查点哈希](results/training_runs.csv) · [全部学习曲线](results/training_curves.csv) · [资源账本](results/resources.json) · [环境版本](configs/environment.json) · [终点自审](results/self_audit.json) |
| 数值、因果和独立重放 | [网格与雅可比检查](results/checks.json) · [因果检查](results/causality.json) · [重放哈希](results/replay.json) |
| 基线效果与附加诊断 | [模型差](results/vs_joint.csv) · [条件信息、控制和 oracle](results/secondary.csv) · [互换实验](results/swap.csv) · [恢复时间与删失](results/recovery.csv) |

## 早期四步与未来分支实验复现

进入本目录后，以下命令从已保存逐回合记录重算 16 步主表。无需 GPU、网络或训练。项目使用 Python 3.12，本机数值包版本见 configs/environment.lock。该文件记录原运行镜像的包版本，包含供应商 PyTorch 构建。

```bash
source env.sh
python src/branch_stats.py
```

下面的命令从**正式分支试验前**的本地提交导出源码和训练得到的粗网格系数，在项目内的新目录重算所有 6144 行未来分支记录。重放校验对象为相同软件栈下不含计时的逐回合表。

```bash
source env.sh
mkdir -p cache
replay_dir=$(mktemp -d "$PWD/cache/reproduction.XXXXXX")
git archive e8f4f63767d6d8292fe39f336f0cc8da6817e97b | tar -x -C "$replay_dir"
(cd "$replay_dir" && python src/branches.py)
sha256sum results/branches.csv "$replay_dir/results/branches.csv"
```

两份 SHA-256 均应为 `497f89bc8cf8653f0b9b426cdfe2ef863e8244b16c7eea6d2be8f1ea23a24785`。主试冻结提交为 `b2bd1e9ae58ee4eab1299d8b82e25b7cd0c9bcff`。结果暴露后才提出的长时预测与适配器扩展各用新 ID。为了重新生成包括训练在内的全部数据，可以在项目内另取干净导出运行以下命令，所需真实数据约 5.12 GiB。完整端到端脚本串联原来分阶段执行的各入口；主结果的干净独立重放已实跑。

```bash
source env.sh
full_dir=$(mktemp -d "$PWD/cache/full-reproduction.XXXXXX")
git archive HEAD | tar -x -C "$full_dir"
(cd "$full_dir" && bash configs/reproduce.sh)
```

## 早期实验状态

- **VERIFIED**。主试和独立确认各 128 回合/系统，五训练种子。长时未来分支另用两批各 128 回合/系统，数字闭环 64 回合/系统。各回合内部的布局、时间、分支和训练重复均不充当独立物理样本。完整多步和变化后误差在 results/paired.csv。对闭环、部分更新、真实迁移的失败门槛均予保留。
- **VERIFIED**。数据生成独立抽取初态、物理、动作、布局和噪声。高维测试中的全场真值只进入评分器或显式 oracle 诊断。工具代码在 src；runs 里有逐次曲线、可加载检查点及原始 CSV，关键评测 CSV 同时压缩归档在版本控制内。真实分片固定 revision 171ca0ef05e3ea13047f0c6d1fe31ec8fb561a38、许可证 CC BY-NC 4.0。实测和模拟独立按坐标核对，绝无逐帧对齐假设。
- **FAILED**。本地窗口条件信息更新没有持续胜过联合 EKF，短期预序贯预测与原四步规划闭环没有跨两系统稳定改善。保留开发期未加界的滤波失稳和时间离散检查失败记录。模型局部雅可比的数值正确性不能消除粗网格动力学误差。
- **BLOCKED**。qzcli 0.6.1 官方刷新授权已过期；PATH 默认版本是 0.1.0。当前账户/计算组/规格的 6 级优先级未确认，作业数与 GPU·小时均为零。取得人工 OAuth 后才能做单 GPU CUDA、挂载写回、日志和退出状态验收。GPU 不影响已交付的 CPU 数值证据。
- **NOT_RUN**。未做外部团队盲测、真实设备动作、未知传感器标定漂移或实测压力回归。候选模型未引入可训练残差分支或多峰后验；对应模块消融不适用。完整场监督和仅可见 u 监督的训练结果分开保存。

所有代码、数据、缓存、图表和实验记录均在本项目根内；只读访问邻近 Womo 及真实数据资产。使用现有 Python/数值软件，不改全局环境。
