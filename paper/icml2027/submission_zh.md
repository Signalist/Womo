# ICML 评审稿与复现材料

**Can Measurement Benefit Rank Flow Predictors and Controllers?** 以 ICML 2027 主会 Datasets, Evaluations and Benchmarks 类型指导写作。正文报告实测圆柱尾流、热对流预测和二维 Navier–Stokes 闭环，再用配平预算的观测器实验解释误差与代价的变化。[主稿](manuscript.pdf) · [摘要](submission_abstract.txt) · [显著性、创新性与中稿判断](assessment_zh.md)

| 本地交付 | 核验 |
|---|---|
| 匿名论文 | 当前研究稿加入了实测工况选择与时域检验。PDF 作者为 Anonymous Authors。 |
| 复现代码与记录 | [补充包](supplement.zip)，上一版补充包共 170 项，包含静止圆柱、热对流、短时闭环及诊断实验。新一轮的逐例结果与运行说明目前位于本分支。 |
| 仅复算流体主结果 | 解包后运行 `bash configs/icml/reproduce.sh flow-stats`，从逐窗口、逐轨迹和逐动作记录复算区间与主图。 |
| 从发布方资产复跑 | 将上述参数换为 `wake`、`convection`、`hydro`，使用项目本地缓存与 CPU 环境。[复现说明](../../configs/icml/reviewer.txt) · [源数据和模型复核](../../results/icml/flow_reproduction.json) |

| 文件 | SHA-256 |
|---|---|
| manuscript.pdf | 41f4fb2dc32ce26a3dabbe0382074dc950943ff60d3e6899e0edd9b3ce9d0ab6 |
| supplement.zip | bda9140a1c95f680ed7ef3426e51c5c1cf45077f18021ad23bd7ca829935c34d |
