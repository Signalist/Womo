# ICML 评审稿与复现材料

**Can Measurement Benefit Rank Flow Predictors and Controllers?** 以 ICML 2027 主会 Datasets, Evaluations and Benchmarks 类型指导写作。正文报告提前锁定的实测翼型选模、受迫圆柱选频与时域检验，并比较热对流预测和原生 Navier–Stokes 闭环。[主稿](manuscript.pdf) · [摘要](submission_abstract.txt) · [显著性、创新性与中稿判断](assessment_zh.md)

| 本地交付 | 核验 |
|---|---|
| 匿名论文 | 当前研究稿加入 14 个测试雷诺数的翼型选模，以及直接按稀疏决策代价校准的圆柱对照。PDF 作者为 Anonymous Authors。 |
| 复现代码与记录 | [补充包](supplement.zip)，上一版补充包共 170 项，包含静止圆柱、热对流、短时闭环及诊断实验。新一轮的逐例结果与运行说明目前位于本分支。 |
| 仅复算流体主结果 | 解包后运行 `bash configs/icml/reproduce.sh flow-stats`，从逐窗口、逐轨迹和逐动作记录复算区间与主图。 |
| 从发布方资产复跑 | 将上述参数换为 `wake`、`convection`、`hydro`，使用项目本地缓存与 CPU 环境。[复现说明](../../configs/icml/reviewer.txt) · [源数据和模型复核](../../results/icml/flow_reproduction.json) |

| 文件 | SHA-256 |
|---|---|
| manuscript.pdf | 899cf7cef8dc9120dec18906f573cae857e04c7513f645fe8661c55e998d5b6f |
| supplement.zip | bda9140a1c95f680ed7ef3426e51c5c1cf45077f18021ad23bd7ca829935c34d |
