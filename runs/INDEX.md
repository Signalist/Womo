# 执行账本

工作根目录见项目 README。科研命令均在 source env.sh 后运行，Python 使用本项目的 .venv。所有科研任务在已有 Inspire Studio notebook 执行，集群作业 ID 为空。没有 GPU、并行多卡、远程提交、测评中止后删题或未处理的失败。计时为单进程单数值线程；离线校验、文献访问与个别独立任务有墙钟重叠。对模型胜负的直接流式复跑逐题依固定种子打乱策略顺序。

| 命令 | 输出/日志 | 状态 |
|---|---|---|
| python src/assets.py；python src/code_sources.py | assets.log、code_sources.log、data/manifests 中的两份来源清单 | 进程完成，HTTP 404/429 单列。OAT 后用 git 固定快照获取，成本论文另通过作者仓储全文核验。 |
| python tests/verify.py 1 smoke；python tests/verify.py 32 physics | smoke.log、physics.log | 0，33 次核验含一个重复冒烟条件 |
| python src/study.py bank/dev/select/test（四次调用） | 同名 .log、_cost.json、分条件 JSON/NPZ | 0，40/32/16/128 个完整条件；成本文件记录当地 PID |
| python src/ranking.py train | train.log、train_cost.json、data/model0..4.npz、downstream.npz | 0，5 个完整训练集 |
| python src/ranking.py select（两次）；python src/evaluate.py select | select_score.log、select_score_v2.log、selection.log | 0，普通前向的第二次锚点推断计入成本后再冻结选择；初次选择集评分耗时文件在同路径被更新，调用计数保留 |
| python src/ranking.py test；python src/evaluate.py test | test_score.log、test_analysis.log、results/test_* | 0，提交 ef573f8 之后首次独立测试 |
| python src/diagnostics.py；python src/dev_multistart.py | test_diagnostics.log、dev_multistart.log | 0，主试排名与开发集双起点回放 |
| python tests/opento.py | opento.log、opento_retry.log、opento_index_fix.log | 1 / 1 / 0。第一次作者核缺少残差所需的 rho 状态；第二次独立装配用了不同展平序；按作者接口修复后两个柔顺度一致 |
| python src/deploy.py；python tests/extra.py | streaming.log、streaming_cost.json、extra.log、results/cold.json | 0，512 次实际部署入口调用，另 6 次全新进程测量 |
| python tests/refine.py；python tests/fine_reference.py | refine.log、fine_reference.log、各自 _cost.json | 0，1536 次细网格检查、768 次二值检查、128 条额外参考轨迹 |
| python src/report_tables.py；python tests/check_archive.py | report_tables.log、check.log | 0，独立网格比较表、展示图、逐题数据和主区间核对 |

资产下载、包安装、源码检查、统计/绘图及解释器启动未全部单独计时。已计时的核心阶段在 results/resources.json 逐项列出，避免把缺测开销写成零。没有使用外部预训练模型；其数据成本和训练成本仍为未知。稀疏求解最耗时阶段为分解，图表对比包含模型筛选时间和独立复核，稀疏分解与回代、粗解与细解分别记账。

PATH 里的 /usr/local/bin/qzcli 实测为 0.1.0，旧接口不支持 auth status 或 res。按 .sii/qzcli-obey 找到 tools/qzcli_tool-v0.6.1/bin/qzcli-local，核验 --version、--help、create --help、avail --help、auth status --check 和 res -u。新版认证检查得到 HTTP 401，资源列表未取得，没有尝试自动登录、设置优先级或提交。同工具可能写入其自身标准认证诊断路径，实验隔离环境不修改这些平台配置。项目内私有认证响应仅限所有者读取，Git 与交付清单排除它们。
