# 证据账本

| 标记 | 证据与来源 | 边界 |
|---|---|---|
| REPRODUCED | 只读核对 ../womo 的 HEAD、GitHub 的 git ls-remote HEAD 和指定历史提交，三者同为 cb6939892f8328d34bfe6383e74c6d098300357d。读取 REPORT 的 Task 11、task_11/{protocol,data}.json 和 research_v4 的报告与资源记录。 | 本轮无更新差异。相邻 womo-trans 当时不存在。未向原项目写回。 |
| REPORTED / NOT_RUN | 历史 Task 11 为待测生成初值 + SIMP；research_v4 将对应 Burgers 计算替代上限报为 9.73%。 | 未在本轮重跑 Burgers 或继承其结论到弹性。 |
| REPRODUCED | 锁定 OpenTO 修订 c553a645a10feb46d4906c899fd354c1f8f2db13，实际下载 NITO_test，2,702,272 字节、5000 行，读取第 0 行的 64×64 二值图、193 个夹持条目、1 个载荷、体积比例和纵横比。数据卡没有总体许可字段、物理单位或真值柔顺度字段。 | 公开图只作接口校验。对外分发代码与本项目自生成结果时可单独重取分片。 |
| REPRODUCED | results/opento.json。pyEDGE 作者 CPU 装配和 SPSOLVE 与 scikit-fem 在同一公开行的功相对差小于 2e-14。源版本 dc5e817497eb7d5517f93b7c79ea463ab2761082。 | 作者代码假定像素展平后 y 较快、平面应力 nu=1/3、二值刚度 +1e-6。CPU 模块急切依赖 CHOLMOD；测试只载入真实所需的 SPSOLVE 类。未运行作者生成训练或整套官方评测。 |
| REFUTED | 此公开行直接将 image[iy,ix] 当作独立 FEM 的物理密度会给出约 1.87e6 柔顺度，和作者核的 3.46145 冲突。修正依据为 pyEDGE 的单元索引，见 tests/opento.py 及两次失败日志。 | 校正只针对该版本接口。主试使用自生成条件和独立的坐标约定。 |
| REPORTED | TopoDiff、OAT、OAT2、OAT3D、TopoEdit、DINO、MR-DINO、Cheng、sTCL、SOLO、CinDM、DiffuMeta 和成本前序，见 novelty_matrix.md。OpenTO/TopoDiT 模型卡 revision e88834bb1de3521f291fb9adc80e7bc54b2b95ee 标 MIT，所查 OAT2 GitHub 路径 404。 | 不把模型卡或代码可读性算成方法复现。原 OAT 源码根目录未见 LICENSE，数据与权重分别记录。 |
| REPRODUCED | 两套 Q4 实现于 32 个开发条件逐位移与功比较、力平衡、能量、残差、滤波梯度 Taylor 和体积检查。results/physics.json。导数 RHS 与独立差分另见 results/cold.json。 | 当前均为二维平面应力静力学。 |
| REPRODUCED | runs/dev、runs/select、runs/test 存各条件所有候选的 36 步轨迹、首次达标/失败和终态设计。results/streaming.csv 另有从入口逐步重跑的实时记录。 | 测试库对算法不可见；参考质量来自评估器。细网格检查另见 results/refine_summary_rows.csv。 |
| REFUTED | 在冻结候选池、预算、网格与有意义效应门槛内，初始柔顺度的精确排序和实测响应重排都未交付预期达标收益。详情见 reports/REPORT.md 和 results/outcomes.csv。 | 排序立即收益和后续最短达标代价是不同目标。不能用前者充当后者的上界。 |
| HYPOTHESIS | 选择未来修正成本较低的候选仍有空间。事后最优只定义机会，简单下游成本回归已实跑。 | 其他可部署的长程策略、新载荷族、设计域或非线性问题留待外部证据。 |
| BLOCKED / NOT_RUN | 当前 notebook 无 CUDA 设备，PATH 中 qzcli 为 0.1.0。按工作区记录找到可执行 0.6.1，实时 auth 检查出现 401，资源查询未获可用配额；未提交 GPU 作业、未设置优先级。 | 认证与外部权重训练成本未纳入本地实验。没有 OAT 生成候选性能比较；通过另一合法设备运行的复验入口在 README。 |

## 有限目录主动验收复核（2026-11-30）

REPRODUCED · 冻结新样本上，对动态标量模量比和联合标量控制的分解节省分别为 89.1% 和 88.7%。REPRODUCED · 64 个真正停止的设计中，最大上界策略比单新场加历史平均快 2.25%，五种判定器交付相同 59 个设计。REFUTED · 在所测设计上改用宽度规划可进一步节省平均部署时间。REPRODUCED · 最短固定列表与 120 个小区间盒的穷举一致，旧 256 个端口目标全部复现。NOT_RUN · 工业样件与其他物理系统。HYPOTHESIS · 对 ICML 竞争力的判断属于主观外推。[研究报告及原始依据](equilibrium/refinement/REPORT.md)

## 空间能量分辨率（2026-11-30）

REPRODUCED · 在 128 个新固定设计上，144/288 个区域的分解节省保留率受查询规则影响，固定顺序为 72.5%，上界选点为 95.2%。REPRODUCED · 在另 32 个全流程设计上，横向配对保留 98.2% 的分解节省。REPRODUCED · 64 个新设计中，逐元素方法对共享预条件器少用 5.61% 的封顶时间，但白箱对照需要更少完整分解。REFUTED · 四个分区在本有限元目录上足以复现逐元素的大部分节省。NOT_RUN · 工业链路传输收益及任意最优分区。[比较及逐题原始数据](equilibrium/resolution/REPORT.md)

## 求解前的记录格式（2026-11-30）

REPRODUCED · 两块小例穷举与容差/容量最优性吻合，128 个固定问题均通过独立物理审计。REPRODUCED · 64 个未见闭环问题中，0.5 MiB/s 软件限速下的无损选择保留所有付费查询序列，较全场减少 10.82% 的平均封顶时间。REFUTED · 未限速时该规则仍带来实质性的本机加速。NOT_RUN · 真实跨机服务和代表性工艺材料目录是否支持相同端到端收益。[实施结果](equilibrium/preflight/REPORT.md)

## 真实材料和流体 · 2026-11-30

REPRODUCED · 两类实测水槽数据逐分量核对原生字节；96 个模拟对流驱动和一个重新积分的七时刻轨迹验证了热通量选型。REPRODUCED · 真实输入的四个机理不同的传输问题和一个实测双相钢图案通过独立物理审计。REFUTED · 用一个短窗口选的最大剪切位置普遍持续到末段；压缩逐元素信息在双相钢本机流程带来端到端省时。NOT_RUN · 新的水槽干预、同一构件真实载荷试验及跨节点实测。[流体原件](equilibrium/fieldstudy/fluid/REPORT.md) · [材料原件](equilibrium/fieldstudy/REPORT.md)


## 区域记录对真实判定的影响

| 状态 | 可复核证据 | 范围 |
|---|---|---|
| REPRODUCED | 128 题的四区与五区记录各自保存两套正能量分配，阈值两侧均可实现；完整记录在名义求解后判定 38 题。 | 变分端点在相容装配类上可达；同一个公开刚度矩阵有唯一响应。 |
| REPRODUCED | 20,520 个候选相邻合并中，141 个使原本已知的合格判定丢失；逐个实际重算，138 次追加一次，3 次追加两次。 | 只占 38 个原本可判定设计中的 4 个；126 个来自同一设计。 |
| REPRODUCED | 32 个实测岩芯截面的模拟 Darcy 反问题，180 组阈值下的全部安装逐例复算；30 组最坏需两个成员查询，按先买哪个分别给出反例。 | 隐藏安装、两种固定方向探针，校准每截面九次求解。 |
| REFUTED | 64 条完整逆向设计中精确与简单共享界逐候选查询相同；精确枚举封顶平均多 2.95 ms。 | 该成本机制和协议内的普遍加速主张。 |
| REFUTED | 全 96 个动作下，前段选频命中后段最优 2/10，固定最低频率命中 4/10。 | 三频子集的 3/3 无法推广；同一雷诺数和频率只有一条实测运行。 |
| REPRODUCED | 51 份官方水槽 Arrow 分片的 96 个实测独立轨迹编号各对应不同 (Re, Hz)。 | 同设备采集，同条件没有可识别的重复运行。 |

[完整证据、强对照与执行命令](equilibrium/decision/REPORT.md)

## 一个区域补读的独立岩芯复验

- **REPRODUCED** 在 Berea 2,008 个允许读数上穷举，固定位置已经消尽开发设置中的逐题理想追加次数。原固定东半区留有 88 次；同读数预算下自适应改进最优固定位置的开发空间为 0。[开发全表](equilibrium/readout/development.json)
- **REPRODUCED** 对独立 Bei 岩芯，事前冻结的阈值、位置和五种接口实际得到 780、44、8、0、0 次成员求解（固相高约定）。改变相别指定时分别为 1,072、104、0、0、0。每个接口每种约定都有 1,280 次名义求解。全部结论由独立装配审核。[校准、费用与逐阈值结果](equilibrium/readout/REPORT.md)
- **NOT_RUN** 留出岩芯上的逐题自适应按开发门槛关闭。少量留出残差本身无法说明重新选点是否值得付费。实测 CT 之外的真实压力、渗透率、测量噪声、更多岩芯和工业部署仍属未验证范围。

## 锐界复杂度、误差和校准

- **REPRODUCED** 63 个非空四顶点图的直接物理能量分配与覆盖预测一致。50 个独立整数规划及 960 个平行装配端点数值夹逼支持有序计算。[证明与独立核验](equilibrium/margins/REPORT.md)
- **REPRODUCED** 64 张新 Darcy 截面，192 个预先校准工作判断中精确区域上界与便宜规则购买序列完全一致。六档灵敏度中仅一档发生改变，共 129 次实际求解。[逐次证书和已购成员](equilibrium/margins/strips.json)
- **REFUTED** 在这些截面上声称原四单元读数在给定误差范围内始终优于旧东半区，或声称九次模板校准后冷启动总更便宜。每一方向都有两块岩芯的反例。[测量成本和误差](equilibrium/margins/statistics.json)
- **NOT_RUN** 实体传感器噪声、工业现场、以及有真实决策标签的稿件录用概率校准。
