# 当前匿名研究稿

Ranking Vector Forecasts with Fixed-Direction Readouts 面向 ICML 的理论贡献评审。论文证明任意秩的精确阈值，给出所有秩三谱的精确方差和实现该方差的抽样规则，区分最坏残差方差、白噪声放大与采到某类数据时的实际评分误差。在实验室焦点测点的 51 个秩三预测上，44 个可直接用前两个奇异值写出最优残差界。[稿件](manuscript.pdf) · [摘要](submission_abstract.txt) · [中文判断](assessment_zh.md)

通道噪声方差不等时，秩二对比的最优风险和整条噪声—残差权衡均有闭式解。一个右预条件矩阵即可复用三方向设计。对任一个可行噪声预算，限制为两种候选方向使最低最坏残差方差翻倍。相同设置数下，六台静止陀螺的实测噪声回放显示混合风险的中位改善 0.11%。[证明](directional_noise_appendix.tex) · [留出结果](../../results/icml/miluv_directional_noise.json)

多窗口定理刻画了秩二下无偏性的代价如何随窗口数变化，并将不同预测差的汇总风险化为带权单窗口问题。等标量预算下，固定方向与自适应整窗采样存在严格的最坏评分风险差距，谱不平衡时还可保证选错代价的分离。预先锁定的 USC-HAD 检验中，十名留出参与者的 120 个完整活动记录上，评分 RMSE 降 28%，但固定第一主方向在全部 120 组均选对胜者。[定理](panel_evaluation.tex) · [主检验](../../results/icml/panel_primary.json)

新增固定总预算定理给出不同窗口之间重新分配读取方向的精确最坏风险。等奇异值秩二下，无偏风险比每窗一束低 20% 到接近 33%。测量方向总数对每次抽样均固定，并同时达到白噪声项的下界。[定理与证明](mixed_budget_appendix.tex)

五条留出来流方向的风洞测试中，在同期实测三台风机功率上，可变分配相对事前选定的等预算整窗方案把评分 RMSE 降低 43%。主要选错代价的区间跨零。下一组预测的选模代价也不支持获益。[原始数据协议](../../configs/icml/turbine_power.md) · [测试结果](../../results/icml/turbine_primary.json)

在 NOAA 的 16 个新站点上，所有规则均在六个候选读数中保留三个，以选择接下来三个小时的模型。针对未来分差的选择规则比事前选定的当期分差基线降低 2.9% 的选错代价，固定读取最近三个值的代价仍最低。理论说明何时当前评分会丢失未来决策所需的信息。[理论与完整表格](deployment_appendix.tex) · [结果](../../results/icml/ndbc_deployment.json)

Falkenberg 现场回放使用实采的固定径向波束，并由独立超声风速计给两种预测打分。21 个留出日上，单束降低了相对无读数预测的选错损失，和等预算整窗方案的差异仍不确定。原生记录从发布方获取，采集几何、逐窗评分和抽样结果都有独立实现可复核。[主检验](../../results/icml/falkenberg_primary.json) · [独立复算](../../results/icml/falkenberg_replay.json)

库克湾现场补验把早期评分与五分钟后的选模效果分开。即使早期用完整阵列评分，后续平均预测误差仍比一直使用校准期选定的模型高 4.12%，限于一天的 96 个时间块。[逐块结果](../../results/icml/cook_blocks.csv)

秩二允许偏差时有精确公式与三个可达设置；秩三由三个配对约束精确刻画。十人穿戴留出检验与 MRI 回放呈现不同的平均风险排序。[预设检验](../../configs/icml/bias_frontier.md) · [结果](../../results/icml/bias_summary.csv)

匿名包包含证明源码、冻结协议、逐窗口数据、复算代码与 SHA-256 清单。原始声学记录由发布方提供；项目内部的第二种实现检查了 1,785 项评分。[复现包](supplement.zip) · [重算入口](../../configs/icml/reviewer.txt) · [核查](../../results/icml/acoustic_verification.json)
