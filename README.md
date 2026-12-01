# 物理逆向设计与优化

在固定流量下，服务端只公开各区域的名义耗散，总量不够时还可以读一次局部能量。当前论文证明怎样在读数返回前判断它能否同时保证全部堵塞强度和尾部风险。储层 15 个困难窗口里原选点保证 14 个，最佳固定位置保证 7 个；另 1 个窗口对所有 62 个读点都有失败回复。德国和巴西的 100 个露头窗口中只有 2 个需要多读，两种方法均通过。工程闭环的加速结论仍为局部 NO_GO。[当前论文](equilibrium/submission/manuscript.pdf) · [理论与实验证据](equilibrium/reuse/REPORT.md) · [逐位置比较图](equilibrium/reuse/read-guarantees.pdf)

- [九块砂岩上的共同风险下界、折衷损失和最强基线](equilibrium/reuse/REPORT.md) · [下一步计划](STATUS.md)
- [重叠缺陷何时可以共用一次分配、固定流量的完整设计与连续压降核验](equilibrium/throughflow/REPORT.md)
- [研究决定与推进判据](STATUS.md) · [九块砂岩上的有界误差选点对照](equilibrium/multirock/REPORT.md)
- [共享能量下的尾部锐界、精确计算的难度与读数误差](equilibrium/margins/REPORT.md)
- [固定四单元能量读数的独立岩芯验证、计费与复现](equilibrium/readout/REPORT.md)
- [阈值何时迫使追加求解、物理反例与完整设计强对照](equilibrium/decision/REPORT.md) · [同一岩芯的三个取向](equilibrium/decision/darcy_witness.pdf)
- [实测圆柱、主动流控与热对流](equilibrium/fieldstudy/fluid/REPORT.md) · [实测材料与实际服务](equilibrium/fieldstudy/REPORT.md)
- [当前结论](STATUS.md) · [新任务求解前选择、完整计时和复现](equilibrium/preflight/REPORT.md) · [修订论文 PDF](equilibrium/submission/manuscript.pdf) · [空间能量、白箱对照及复现](equilibrium/resolution/REPORT.md) · [上一版投稿评估](equilibrium/refinement/REPORT.md)
- [空间分辨率实验协议](equilibrium/resolution/protocol.md) · [标量与场对照协议](equilibrium/refinement/registration.md) · [原冻结实验及复现](equilibrium/README.md) · [原实验注册](equilibrium/configs/holdout.md) · [理论证明](equilibrium/reports/theory.md)
- [逐问题结果](equilibrium/results/holdout) · [证据账本](equilibrium/evidence_ledger.md) · [最近前序](equilibrium/reports/related.md)

上一个研究问题考察固定四个检索候选的一次响应重排，结论为 NO_GO。不可变快照是 Git 提交 4c08417，原始说明和状态文件以相同内容哈希保存在 reports/initial。原研究的数据、测试与分析均保留在仓库根目录原位置。

[前项完整报告](reports/REPORT.md) · [前项执行说明](reports/initial/README.md)
