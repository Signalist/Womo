# ICML 匿名评审稿与复现材料

**Choosing a Flow Predictor from Sparse Calibration Measurements** 以 ICML 2027 主会 Datasets, Evaluations and Benchmarks 为写作目标。[英文稿](manuscript.pdf) · [摘要](submission_abstract.txt) · [显著性、创新性与中稿判断](assessment_zh.md)

| 材料 | 已完成的核验 |
|---|---|
| 匿名论文 | 共 19 页，参考文献始于第 5 页，附录始于第 7 页，作者元数据为 Anonymous Authors。 |
| [评审包](supplement.zip) | 316 个条目，含逐记录结果、冻结规则、数据来源、代码、训练权重、曲线与 SHA256SUMS。发布方速度场与模型按需取回。 |
| 离线复算 | 在最终评审包的全新解包目录中先核对全部哈希，然后删除 13 个新增派生统计和 1 幅附录图。运行 `bash configs/icml/reproduce.sh quick` 重建，再次通过全部 SHA-256 检查。`flow-stats` 是其中的流体统计入口。 |
| 从源复跑 | `transfer` 在空目录重新取得新增圆柱与流固耦合数据、权重和代码。23 份实验文件逐字节一致。独立从源读取 312 段速度并重算 180 项圆柱活动均值，最大绝对差为 1.25×10⁻¹⁶。[复跑记录](../../results/icml/transfer_reproduction.json) · [源数据核验](../../results/icml/transfer_audit.json) |
| 其余研究 | `prospective` 重算原翼型与圆柱结果，`grid-area` 核对球面与剪切流面积，`long-flow` 核对完整数字回合，`train-flow-policies` 与 `flow-policies` 处理附录的训练与评估。[运行说明](../../configs/icml/reviewer.txt) · [计算账本](../../results/icml/resources.json) |

| 文件 | SHA-256 |
|---|---|
| manuscript.pdf | `c605f74528563da92e1a2573f5250732934b956b310e46d82119f3f10cbff680` |
| supplement.zip | `2192cab02b065b3a695b6a99a5d35d88a890030a44a7a8b326fd38a8df714f87` |
