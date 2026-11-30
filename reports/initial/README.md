# Womo inverse · 物理逆向设计的成本检验

**NO_GO。** 在 32×16 二维弹性、一次性选择四个历史初值的实验中，更准确地预测初始柔顺度没有达到预登记的达标成本收益。全部 128 个独立问题均纳入。跨分辨率资格认定是另一项实测限制。[完整报告](reports/REPORT.md) · [证据账本](evidence_ledger.md) · [前序矩阵](novelty_matrix.md) · [决策记录](decision_log.md)

## 快速复核

在原项目目录执行。命令从已保存的逐题记录重算主端点，不训练模型或改变冻结的方法选择。

```bash
cd /inspire/hdd/project/project-public/wangxiyun-240108080030/tunnel/PRJ/womo-inverse
source env.sh
sha256sum --quiet -c data/manifests/checksums.sha256
python tests/check_archive.py
```

主研究冻结提交为 `ef573f8`，含物理实现、模型和主效应统计。当前 HEAD 还包含后续复验、图表和原始证据。逐条件文件为 `runs/{dev,select,test}/<seed>.json` 和同名 NPZ。前者含条件、检索 ID、计时和验证值，后者含每步的真实柔顺度、可行标志、累计时间和各分支两个设计见证。源文件在 `src/`，环境在 `.venv/`，下载在 `sources/`，该目录的外部源文件未纳入项目 Git 历史。自生成数据和测试记录保存在本项目。

## 独立重放

为保留原始计时，可在主项目的 .tmp 下创建一个独立重放目录，在其中运行下列步骤。此命令使用本地已安装的 NumPy、SciPy 等只读依赖，单独写入虚拟环境和缓存。完整环境版本在 data/manifests/environment.json。

```bash
project=/inspire/hdd/project/project-public/wangxiyun-240108080030/tunnel/PRJ/womo-inverse
replay_dir=$(mktemp -d "$project/.tmp/replay-XXXXXX")
git -C "$project" archive HEAD | tar -x -C "$replay_dir"
cd "$replay_dir"
mkdir -p .tmp .cache sources runs results data/manifests
source env.sh
python3 -m venv --system-site-packages .venv
.venv/bin/python -m pip install --disable-pip-version-check scikit-fem==11.0.0
python tests/verify.py 1 smoke
python tests/verify.py 32 physics
python src/study.py bank
python src/study.py dev
python src/study.py select
python src/ranking.py train
python src/ranking.py select
python src/evaluate.py select
python src/study.py test
python src/ranking.py test
python src/evaluate.py test
python src/diagnostics.py
python src/deploy.py
python tests/extra.py
python tests/refine.py
python tests/fine_reference.py
python src/report_tables.py
```

复跑以每个问题为粒度，本项目记录的单线程物理实验约为数分钟。重放的真实墙钟会随节点而变，求解步数和同一输入的标量结果可作确定性检查。主试每种策略在同一候选分支上的轨迹只需付费生成一次；从在线入口重放则只执行所选分支。测试参考质量是评估条件，不是已知最优拓扑。固定生成器与区间的细节见 configs/protocol.json。测试阶段始终使用原先选出的策略，改变选择文件需显式调用开发命令。

## 公开样例和生成分支

独立复核 OpenTO 时使用原有分片与作者 CPU 内核。在同一重放目录执行以下命令即可取得本项目用过的两个精确版本。外网服务限流时，原工作目录 sources 中留有成功读取的副本，哈希见清单。

```bash
source env.sh
curl --fail --location 'https://huggingface.co/datasets/OpenTO/OpenTO/resolve/c553a645a10feb46d4906c899fd354c1f8f2db13/data/NITO_test-00000-of-00001.parquet' -o sources/open_sample.parquet
git init -q sources/OAT
git -C sources/OAT fetch --depth=1 https://github.com/ahnobari/OptimizeAnyTopology.git dc5e817497eb7d5517f93b7c79ea463ab2761082
git -C sources/OAT checkout -q --detach FETCH_HEAD
python tests/opento.py
```

作者版本默认参数与本项目的弹性参数不同。该公开行用作者材料、二值评测和像素到单元映射，主试用自生成条件。载荷和支撑字段均实读。外部代码、数据和权重许可分别登记，整套 OAT 的根目录及 OpenTO 总数据许可未明确。本项目不转发外部论文、分片或权重。sources 中原始资料仅供本机核查。

OAT 一代的作者生成入口为固定版本的 `scripts/GenerateSolutions.py`，NFAE 和 LDM 权重由作者提供。公开 README 同时提供 GenerateSolutions、RunComplianceTest 的参数。本机没有 GPU；指定新版 qzcli 的实时认证和资源查询未成功，没有 GPU 作业在运行。若单独恢复“让生成器改变候选池”的研究，应先完成合法认证、在授权硬件执行作者冒烟，并为新候选分布重新注册独立问题；原试验的 NO_GO 已有终态。TopoDiT 的模型卡和推断片段已核验，所查作者 OAT2 仓库地址未解析，外部预训练成本未知。[作者 OAT 代码](https://github.com/ahnobari/OptimizeAnyTopology/tree/dc5e817497eb7d5517f93b7c79ea463ab2761082) · [TopoDiT 模型卡](https://huggingface.co/OpenTO/TopoDiT)

## 记录索引

| 内容 | 文件 |
|---|---|
| 状态、停止理由与方法转向 | STATUS.md、decision_log.md |
| 冻结定义、阈值与独立划分 | configs/protocol.json、configs/selection.json、data/manifests/splits.json |
| 主试逐题时间/次数/质量、排名、区间 | results/test_endpoints.json、results/test_scores.json、results/outcomes.csv、results/ranks.csv |
| 直接在线复验、冷启动、高分辨率校验 | results/streaming.csv、results/cold.json、results/refine_summary_rows.csv、results/fine_reference.csv |
| 真实资源、外部版本与日志 | resource_budget.yaml、results/resources.json、data/manifests、runs |
