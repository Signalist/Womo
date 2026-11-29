# Womo 物理世界智能路线验证

[完整研究报告](REPORT.md)包含十三条研究路线的前序、数据审计、实验与筛选结论。三项实际运行的实验分别检验了带噪观测下的方程识别、主动数值实验的选点策略，以及 GFM 波形代理的误差放行规则。

| 实验 | 可复核材料 |
|---|---|
| Task 07 方程识别 | [公开 Burgers 算例结果](task_07/burgers/result.json) · [逐次系数与误差](task_07/burgers/rows.csv) |
| Task 09 主动数值实验 | [两项方程库](task_09/replication_2/result.json) · [三项方程库](task_09/replication_3/result.json) · [配对误差图](task_09/query_comparison.png) |
| Task 13 代理误差判断 | [逐请求结果](task_13/rows.csv) · [72 条仿真重算记录](task_13/replay.json) |

Task 07 的公开 Burgers 实验从作者仓库读取原始输入。在本仓库根目录运行以下命令可取得相同文件并核对 SHA-256。[PDE-FIND 原始数据](https://github.com/snagcliffs/PDE-FIND/blob/master/Datasets/burgers.mat)

```bash
curl -fL https://raw.githubusercontent.com/snagcliffs/PDE-FIND/master/Datasets/burgers.mat -o task_07/burgers/burgers.mat
echo 'a3e94965062ff4fc4b473c0909e0b1fb891dbc740dd7359743f38b351a281b8e  task_07/burgers/burgers.mat' | sha256sum -c -
```

Task 13 的波形重算依赖原研究工作区中的 GFM 冻结权重、求解器和仿真数据。报告中以 `../` 开头的链接也是该工作区的本地引用。各项实验的命令、种子、软件版本和退出状态保存在对应的 `runs/` 目录。[原工作区交付核验记录](audit/verification.json)
