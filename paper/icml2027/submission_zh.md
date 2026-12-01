# ICML 评审稿与复现材料

**Can Measurement Benefit Rank Flow Predictors and Controllers?** 以 ICML 2027 主会 Datasets, Evaluations and Benchmarks 贡献类型为写作目标。[英文稿](manuscript.pdf) · [摘要](submission_abstract.txt) · [显著性、创新性与中稿判断](assessment_zh.md)

| 本地材料 | 核验 |
|---|---|
| 匿名论文 | 共 18 页。参考文献始于第 7 页，附录始于第 9 页。PDF 作者为 Anonymous Authors。 |
| [复现包](supplement.zip) | 共 279 个文件，包括原始计分记录、冻结的窗口和规则、训练曲线、八份新策略权重，以及 SHA256SUMS。实测速度场和发布方权重可从锁定版本按需取回。 |
| 离线复算 | 解包后先执行 `sha256sum -c SHA256SUMS`，再执行 `bash configs/icml/reproduce.sh flow-stats`。在全新解包目录中删除 19 份派生表图后，离线从原始记录重建，19 项与包内文件的 SHA-256 全部一致。`bash configs/icml/reproduce.sh quick` 另含配对控制和附录诊断，已在另一份全新解包目录中完整通过。 |
| 从源复跑 | `prospective` 对翼型和受迫圆柱重新推理，`grid-area` 从发布方读取归档流场，`long-flow` 执行三档黏度的完整回合，`train-flow-policies`、`flow-policies` 分别重新训练和评估控制器。均作为复现脚本的参数使用。[复现说明](../../configs/icml/reviewer.txt) · [实测复验结果](../../results/icml/selection_reproduction.json) · [计算账本](../../results/icml/resources.json) |

| 文件 | SHA-256 |
|---|---|
| manuscript.pdf | 9fb0203513b10127b547a58f9e4d2311aac882d8ab4d429f6622c0219c9799e5 |
| supplement.zip | 72a36604bd04c274f02dd5268c8373676aadf06c1386a5661619b5802a962718 |
