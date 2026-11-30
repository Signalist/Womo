# 不完整观测下的物理适应

**独立复验支持的结论。** 在两个数字 PDE 系统中，同一位置跨动作相位的读数提高了对驱动增益的估计精度。这个差别能否传到真正未见的未来场取决于未来命令。在独立 Fourier/RK4 真值上，连续 16 步同向驱动时，Burgers 隐藏场 MSE 从 0.09270 降至 0.03599，反应扩散从 0.03533 降至 0.01316。等能量交替驱动未见同样的稳定改善。采用相同规划器的实际闭环代价也未建立优势。

**论文状态。** 已形成可供审阅的机制与基准研究稿；范围限于已知测点、规定激励、低维驱动上下文及两个一维非线性系统。通用新方法论文门槛 FAILED。两条实测轨迹检验模拟迁移边界，无法验证有动作标签的实机主张。独立复验包含新回合、独立真值实现和从冻结提交重放，未经过独立团队复核。GPU 平台端到端验收 BLOCKED，所有报告的训练和计算均已在 CPU 完成。未上传数据、推送远程或投稿。

| 查阅内容 | 入口 |
|---|---|
| 研究问题、对照、主表及失败边界 | [论文草稿](paper.md) · [主图](results/history_future.pdf) |
| 研究过程与前序 | [研究日志](research_log.md) · [Womo 审计](evidence_audit.md) · [相关工作矩阵](related_work_matrix.md) |
| 从主张追到原始记录 | [主张索引](claims.csv) · [逐回合及运行哈希](results/run_manifest.json) · [原始评测归档](results/raw) |
| 协议与数据 | [主试冻结](configs/protocol.md) · [未来命令独立确认](configs/branch-protocol.md) · [新增对照](configs/additional.md) · [数据清单](results/data_manifest.json) |
| 训练、模型与资源 | [训练记录和检查点哈希](results/training_runs.csv) · [全部学习曲线](results/training_curves.csv) · [资源账本](results/resources.json) · [环境版本](configs/environment.json) · [终点自审](results/self_audit.json) |
| 数值、因果和独立重放 | [网格与雅可比检查](results/checks.json) · [因果检查](results/causality.json) · [重放哈希](results/replay.json) |
| 基线效果与附加诊断 | [模型差](results/vs_joint.csv) · [条件信息、控制和 oracle](results/secondary.csv) · [互换实验](results/swap.csv) · [恢复时间与删失](results/recovery.csv) |

## 最短复现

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

## 研究资产与状态

- **VERIFIED**。主试和独立确认各 128 回合/系统，五训练种子。长时未来分支另用两批各 128 回合/系统，数字闭环 64 回合/系统。各回合内部的布局、时间、分支和训练重复均不充当独立物理样本。完整多步和变化后误差在 results/paired.csv。对闭环、部分更新、真实迁移的失败门槛均予保留。
- **VERIFIED**。数据生成独立抽取初态、物理、动作、布局和噪声。高维测试中的全场真值只进入评分器或显式 oracle 诊断。工具代码在 src；runs 里有逐次曲线、可加载检查点及原始 CSV，关键评测 CSV 同时压缩归档在版本控制内。真实分片固定 revision 171ca0ef05e3ea13047f0c6d1fe31ec8fb561a38、许可证 CC BY-NC 4.0。实测和模拟独立按坐标核对，绝无逐帧对齐假设。
- **FAILED**。本地窗口条件信息更新没有持续胜过联合 EKF，短期预序贯预测与实际闭环没有跨两系统稳定改善。保留开发期未加界的滤波失稳和时间离散检查失败记录。模型局部雅可比的数值正确性不能消除粗网格动力学误差。
- **BLOCKED**。qzcli 0.6.1 官方刷新授权已过期；PATH 默认版本是 0.1.0。当前账户/计算组/规格的 6 级优先级未确认，作业数与 GPU·小时均为零。取得人工 OAuth 后才能做单 GPU CUDA、挂载写回、日志和退出状态验收。GPU 不影响已交付的 CPU 数值证据。
- **NOT_RUN**。未做外部团队盲测、真实设备动作、未知传感器标定漂移或实测压力回归。候选模型未引入可训练残差分支或多峰后验；对应模块消融不适用。完整场监督和仅可见 u 监督的训练结果分开保存。

所有代码、数据、缓存、图表和实验记录均在本项目根内；只读访问邻近 Womo 及真实数据资产。使用现有 Python/数值软件，不改全局环境。
