# 正式图表与数据来源

> 发布版保留研究结果与出处。标为“本地归档”的路径相对原项目根目录，所指原始运行记录、过程文档和图表不可随课程仓库公开。

本地归档中的 PNG 是既有审核图表的逐字节副本。每条记录均列出数据及报告。动态实验的指标与派发以 SQLite 和事件日志为权威，原运行通信 CSV 用于核对通信和版本。CSV 并无该指标时，清单会另外列出确切的权威来源。

## F01 静态强异构 Accuracy–模拟时间

整体实验臂在等模拟时间下的验证曲线。1,500 秒处查看共同支持范围内的末次完整聚合。 时间为模拟秒。FedEff-Capped 仅有初始化观测。全员与 RB 的工作量不同。

建议页码 7。已索引 70 份原运行 CSV。 可用图（本地归档 `outputs/presentation/stage8/figures/F01_accuracy_time.png`） · 原审核报告（本地归档 `docs/STAGE7B1A_ANALYSIS_AUDIT.md`）

原 CSV 示例 opportunities.csv（本地归档 `outputs/experiments/stage7b1/20261201T115000Z-cf75/seed_7211/FedAvg/opportunities.csv`） · communication_ledger.csv（本地归档 `outputs/experiments/stage7b1/20261201T115000Z-cf75/seed_7211/FedAvg/communication_ledger.csv`）

## F02 静态强异构 Accuracy–累计通信

在十进制 GB 口径下比较七臂。30 GB 与 1,500 秒可能给出不同排序。 以已发生的模型通信计量。机会编号和累计通信字节各自记录。

建议页码 7、15。已索引 70 份原运行 CSV。 可用图（本地归档 `outputs/presentation/stage8/figures/F02_accuracy_communication.png`） · 原审核报告（本地归档 `docs/STAGE7B1A_ANALYSIS_AUDIT.md`）

原 CSV 示例 opportunities.csv（本地归档 `outputs/experiments/stage7b1/20261201T115000Z-cf75/seed_7211/FedAvg/opportunities.csv`） · communication_ledger.csv（本地归档 `outputs/experiments/stage7b1/20261201T115000Z-cf75/seed_7211/FedAvg/communication_ledger.csv`）

## F03 静态 1,500 秒 B2−B1 配对差

五对均落在机会 40，均差 −0.28 pp，描述性 95% 区间 [−0.90, +0.28] pp。 只用于 7B-1 静态 Label Skew 固定时间主比较。

建议页码 8。已索引 20 份原运行 CSV。 可用图（本地归档 `outputs/presentation/stage8/figures/F03_primary_paired_accuracy.png`） · 原审核报告（本地归档 `docs/STAGE7B1A_ANALYSIS_AUDIT.md`）

图表数据 primary_paired_seeds.csv（本地归档 `outputs/analysis/stage7b1a-20261204-cf75/primary_paired_seeds.csv`）

原 CSV 示例 opportunities.csv（本地归档 `outputs/experiments/stage7b1/20261201T115000Z-cf75/seed_7211/RB-B1-M0-AVG/opportunities.csv`） · communication_ledger.csv（本地归档 `outputs/experiments/stage7b1/20261201T115000Z-cf75/seed_7211/RB-B1-M0-AVG/communication_ledger.csv`）

其他权威记录示例 primary_bootstrap.json（本地归档 `outputs/analysis/stage7b1a-20261204-cf75/primary_bootstrap.json`）。完整逐臂路径见 机器可读清单（本地归档 `outputs/presentation/stage8/figure_sources.json`）。

## F04 静态可行客户端公平性

显示八名可行客户端的公平性与种子内 B1/B2 对照。 客户端 8、9 始终不可行，条件参与率为 N/A，排除于可行客户端 Jain 分母。

建议页码 8。已索引 10 份原运行 CSV。 可用图（本地归档 `outputs/presentation/stage8/figures/F04_b1_b2_fairness.png`） · 原审核报告（本地归档 `docs/STAGE7B1A_ANALYSIS_AUDIT.md`）

图表数据 fairness_by_seed_arm.csv（本地归档 `outputs/analysis/stage7b1a-20261204-cf75/fairness_by_seed_arm.csv`） · client_fairness.csv（本地归档 `outputs/analysis/stage7b1a-20261204-cf75/client_fairness.csv`）

原 CSV 示例 participation.csv（本地归档 `outputs/experiments/stage7b1/20261201T115000Z-cf75/seed_7211/RB-B1-M0-AVG/participation.csv`）

## F05 A 场景恢复后目标客户端纳入

机会 60–79，客户端 8、9 从 140/200 到 200/200，两种划分相同。 逐客户端柱高是每种子 20 个机会内纳入次数的均值，误差条为样本标准差。

建议页码 9。已索引 20 份原运行 CSV。 可用图（本地归档 `outputs/presentation/stage8/figures/F05_05_recovered_client_coverage.png`） · 原审核报告（本地归档 `docs/STAGE7B3D_FINAL_ANALYSIS.md`）

图表数据 fairness_by_client.csv（本地归档 `outputs/analysis/stage7b3d/fairness_by_client.csv`） · client_fairness.csv（本地归档 `outputs/experiments/stage7b2/release-20261204-rg/analysis/client_fairness.csv`）

原 CSV 示例 communication.csv（本地归档 `outputs/experiments/stage7b2/release-20261204-rg/A/seed_7211/RB-B1-M0-AVG/communication.csv`）

其他权威记录示例 events.jsonl（本地归档 `outputs/experiments/stage7b2/release-20261204-rg/A/seed_7211/RB-B1-M0-AVG/events.jsonl`）。完整逐臂路径见 机器可读清单（本地归档 `outputs/presentation/stage8/figure_sources.json`）。

## F06 分窗口参与公平性

A 短恢复窗口 Jain 及 CV 变差，最长可行未选缩短，全程 Jain 改善。 同一行先固定场景、划分和机会窗口。仅对至少一次可行者计算 Jain 与 CV。

建议页码 10。已索引 40 份原运行 CSV。 可用图（本地归档 `outputs/presentation/stage8/figures/F06_04_window_fairness.png`） · 原审核报告（本地归档 `docs/STAGE7B3D_FINAL_ANALYSIS.md`）

图表数据 fairness_comparison.csv（本地归档 `outputs/analysis/stage7b3d/fairness_comparison.csv`） · recovery_variance_decomposition.csv（本地归档 `outputs/analysis/stage7b3d/recovery_variance_decomposition.csv`）

原 CSV 示例 participation.csv（本地归档 `outputs/experiments/stage7b1/20261201T115000Z-cf75/seed_7211/RB-B1-M0-AVG/participation.csv`） · communication.csv（本地归档 `outputs/experiments/stage7b2/release-20261204-rg/A/seed_7211/RB-B1-M0-AVG/communication.csv`）

其他权威记录示例 events.jsonl（本地归档 `outputs/experiments/stage7b2/release-20261204-rg/A/seed_7211/RB-B1-M0-AVG/events.jsonl`）。完整逐臂路径见 机器可读清单（本地归档 `outputs/presentation/stage8/figure_sources.json`）。

## F07 B 场景非瓶颈上行与同步轮时

客户端 0 上行约节省 1.651732 秒，等待增加同量，同步轮时 37.125661 秒。 堆叠柱为客户端 0 的部分路径与等待，折线为全局轮时。

建议页码 11。已索引 10 份原运行 CSV。 可用图（本地归档 `outputs/presentation/stage8/figures/F07_06_non_bottleneck_uplink.png`） · 原审核报告（本地归档 `docs/STAGE7B3D_FINAL_ANALYSIS.md`）

图表数据 scenario_B_timing.csv（本地归档 `outputs/analysis/stage7b3d/scenario_B_timing.csv`） · scenario_B_link_and_dispatch.csv（本地归档 `outputs/experiments/stage7b2/release-20261204-rg/analysis/scenario_B_link_and_dispatch.csv`）

原 CSV 示例 communication.csv（本地归档 `outputs/experiments/stage7b2/release-20261204-rg/B/seed_7211/RB-B1-M0-AVG/communication.csv`）

其他权威记录示例 events.jsonl（本地归档 `outputs/experiments/stage7b2/release-20261204-rg/B/seed_7211/RB-B1-M0-AVG/events.jsonl`）。完整逐臂路径见 机器可读清单（本地归档 `outputs/presentation/stage8/figure_sources.json`）。

## F08 机会 79 的跨划分交互

配对交互均值 −0.04 pp，描述性 95% 区间 [−0.86, +0.74] pp。 唯一主要科学终点。五个种子重采样，零是方向参照。

建议页码 12。已索引 20 份原运行 CSV。 可用图（本地归档 `outputs/presentation/stage8/figures/F08_01_primary_interaction.png`） · 原审核报告（本地归档 `docs/STAGE7B3D_FINAL_ANALYSIS.md`）

图表数据 primary_endpoint_audit.csv（本地归档 `outputs/analysis/stage7b3d/primary_endpoint_audit.csv`） · paired_interactions.csv（本地归档 `outputs/analysis/stage7b3d/paired_interactions.csv`）

原 CSV 示例 communication.csv（本地归档 `outputs/experiments/stage7b2/release-20261204-rg/A/seed_7211/RB-B1-M0-AVG/communication.csv`）

其他权威记录示例 run.sqlite3（本地归档 `outputs/experiments/stage7b2/release-20261204-rg/A/seed_7211/RB-B1-M0-AVG/run.sqlite3`）。完整逐臂路径见 机器可读清单（本地归档 `outputs/presentation/stage8/figure_sources.json`）。

## F09 机会 79 和 95 的 pooled Accuracy

四种设置的等机会 Accuracy，每条灰线连接同一种子的 B1 与 B2。 误差条是样本标准差。场景 B 的两个机会都在干预结束后。

建议页码 13。已索引 50 份原运行 CSV。 可用图（本地归档 `outputs/presentation/stage8/figures/F09_02_accuracy_exact_opportunities.png`） · 原审核报告（本地归档 `docs/STAGE7B3D_FINAL_ANALYSIS.md`）

图表数据 model_comparison.csv（本地归档 `outputs/analysis/stage7b3d/model_comparison.csv`）

原 CSV 示例 opportunities.csv（本地归档 `outputs/experiments/stage7b1/20261201T115000Z-cf75/seed_7211/RB-B1-M0-AVG/opportunities.csv`） · communication_ledger.csv（本地归档 `outputs/experiments/stage7b1/20261201T115000Z-cf75/seed_7211/RB-B1-M0-AVG/communication_ledger.csv`） · communication.csv（本地归档 `outputs/experiments/stage7b2/release-20261204-rg/A/seed_7211/RB-B1-M0-AVG/communication.csv`）

其他权威记录示例 events.jsonl（本地归档 `outputs/experiments/stage7b2/release-20261204-rg/A/seed_7211/RB-B1-M0-AVG/events.jsonl`）。完整逐臂路径见 机器可读清单（本地归档 `outputs/presentation/stage8/figure_sources.json`）。

## F10 Loss、Macro-F1 和最差客户端 Accuracy 配对差

次级模型代价随场景、机会和指标变化，逐种子点与均值同时展示。 静态和 B 在机会 79 缺少最差客户端评估。A 跨划分使用共同 Label Skew 评估组。

建议页码 13。已索引 60 份原运行 CSV。 可用图（本地归档 `outputs/presentation/stage8/figures/F10_03_secondary_paired_metrics.png`） · 原审核报告（本地归档 `docs/STAGE7B3D_FINAL_ANALYSIS.md`）

图表数据 model_paired_seed_differences.csv（本地归档 `outputs/analysis/stage7b3d/model_paired_seed_differences.csv`） · model_paired_summary.csv（本地归档 `outputs/analysis/stage7b3d/model_paired_summary.csv`）

原 CSV 示例 opportunities.csv（本地归档 `outputs/experiments/stage7b1/20261201T115000Z-cf75/seed_7211/RB-B1-M0-AVG/opportunities.csv`） · communication_ledger.csv（本地归档 `outputs/experiments/stage7b1/20261201T115000Z-cf75/seed_7211/RB-B1-M0-AVG/communication_ledger.csv`） · communication.csv（本地归档 `outputs/experiments/stage7b2/release-20261204-rg/A/seed_7211/RB-B1-M0-AVG/communication.csv`） · checkpoint_client_validation.csv（本地归档 `outputs/experiments/stage7b1/20261201T115000Z-cf75/seed_7211/RB-B1-M0-AVG/checkpoint_client_validation.csv`）

其他权威记录示例 events.jsonl（本地归档 `outputs/experiments/stage7b2/release-20261204-rg/A/seed_7211/RB-B1-M0-AVG/events.jsonl`）。完整逐臂路径见 机器可读清单（本地归档 `outputs/presentation/stage8/figure_sources.json`）。

## F11 四种设置的 Accuracy–机会轨迹

以相同机会序号展示 B1/B2 的验证轨迹。每臂完整执行相同工作量。 阴影为五种子样本标准差。A 标出机会 60，B 标出机会 25–59。

建议页码 15。已索引 50 份原运行 CSV。 可用图（本地归档 `outputs/presentation/stage8/figures/F11_07_accuracy_trajectories.png`） · 原审核报告（本地归档 `docs/STAGE7B3D_FINAL_ANALYSIS.md`）

原 CSV 示例 opportunities.csv（本地归档 `outputs/experiments/stage7b1/20261201T115000Z-cf75/seed_7211/RB-B1-M0-AVG/opportunities.csv`） · communication_ledger.csv（本地归档 `outputs/experiments/stage7b1/20261201T115000Z-cf75/seed_7211/RB-B1-M0-AVG/communication_ledger.csv`） · communication.csv（本地归档 `outputs/experiments/stage7b2/release-20261204-rg/A/seed_7211/RB-B1-M0-AVG/communication.csv`）

其他权威记录示例 events.jsonl（本地归档 `outputs/experiments/stage7b2/release-20261204-rg/A/seed_7211/RB-B1-M0-AVG/events.jsonl`）。完整逐臂路径见 机器可读清单（本地归档 `outputs/presentation/stage8/figure_sources.json`）。

## F12 RA 的 MB-Observe 独占监测计时

区分独占墙钟、CPU 累加与 CUDA 区间，并记录预算预留超限。 仅属于 RA 的 MB 监测配对。预算 preliminary，MB-GainStop 未进入正式排名。

建议页码 16。已索引 20 份原运行 CSV。 可用图（本地归档 `outputs/presentation/stage8/figures/F12_ra_mb_monitoring_cost.png`） · 原审核报告（本地归档 `docs/STAGE7B1A_ANALYSIS_AUDIT.md`）

图表数据 monitoring_costs.csv（本地归档 `outputs/analysis/stage7b1a-20261204-cf75/monitoring_costs.csv`）

原 CSV 示例 runtime_costs.csv（本地归档 `outputs/experiments/stage7b1/20261201T115000Z-cf75/seed_7211/RA-M0-AVG/runtime_costs.csv`） · monitoring_trace.csv（本地归档 `outputs/experiments/stage7b1/20261201T115000Z-cf75/seed_7211/RA-M0-AVG/monitoring_trace.csv`）
