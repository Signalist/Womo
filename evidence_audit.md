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
