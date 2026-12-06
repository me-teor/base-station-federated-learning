# 课程答辩逐页提纲

> 发布版保留研究结果与出处。标为“本地归档”的路径相对原项目根目录，所指原始运行记录、过程文档和图表不可随课程仓库公开。

建议 14 页正稿、2 页附录。使用 16:9 页面。每页保留一个主要结论。图表优先整图插入，保留坐标轴、图例、误差条和原图标题。演讲备注中的路径用于查证，投影页脚使用对应报告名称。 [图表和数据来源](FIGURE_SOURCES.md)

## 01 面向动态异构边缘网络的联邦巡检训练研究

- **页面内容**　副标题用“基于 CIFAR-10 的同步联邦学习实验”。课程、负责人和汇报日期按课程模板填写。
- **口播**　考虑多个基站本地数据和资源不同的情况。问题是怎样决定一次参与的训练量，以及资源恢复后哪些站点应先参与。
- **素材与出处**　[课程研究报告](../../../docs/FINAL_COURSE_RESEARCH_REPORT.md) · 项目计划（本地归档 `docs/PROJECT_PLAN.md`）

## 02 资源约束、训练量和参与公平性

- **页面内容**　三列列出等预算效率、Non-IID 与局部漂移、自适应训练和参与排序。开头简述核心观察，恢复后目标客户端的纳入改善，短期全体均匀性和模型指标需要另行检查。
- **口播**　说明效率以模拟时间、字节、实际 SGD 步数分别比较。说明真实数据规模与模拟资源边界。
- **关键证据**　B2 的恢复窗口目标纳入 140/200→200/200。机会 79 的跨划分交互方向尚不稳定。
- **素材与出处**　实验设计（本地归档 `docs/EXPERIMENT_DESIGN.md`） · 综合正式审计（本地归档 `docs/STAGE7B3D_FINAL_ANALYSIS.md`）

## 03 同步联邦学习如何计时和计费

- **页面内容**　用可编辑流程框排列“资源快照与派发 → 下发模型 → 客户端本地 SGD → 上传 → 同步屏障与服务端聚合”。页下展示并行客户端路径和最大路径公式。
- **口播**　区分 Epoch、实际 SGD Step、机会、通信轮及成功上传。在完整机会中，一名选中并成功传输的客户端上传一次。最长路径已经包含同步等待。
- **关键数据**　完整模型 44,734,408 字节。七人双向传输 626,281,712 字节/机会。模拟轮时按并行最大路径，真实训练墙钟来自单 GPU 串行。
- **素材与出处**　通信模型（本地归档 `docs/NETWORK_MODEL.md`） · 计算模型（本地归档 `docs/COMPUTATION_MODEL.md`） · 原始通信账本示例（本地归档 `outputs/experiments/stage7b2/release-20261204-rg/A/seed_7211/RB-B1-M0-AVG/communication.csv`）

## 04 四种方法处理的异构来源

- **页面内容**　FedAvg 样本量加权、FedNova 实际步数归一化、FedEff 服务端资源预算、FedStop 客户端边际净收益。用一张四行可编辑比较表显示各方法改变的位置。
- **口播**　区分聚合规则与本地训练或停止规则。说明 FedEff-Capped 为项目实现，增加了 Epoch 上限和不可行处理。FedStop 用完整 Loss 的额外评估和漂移预测。
- **关键数据**　E3 等步数哨兵每客户端 48 步，FedAvg 与 FedNova 最大可训练张量差约 2.38×10⁻⁷，符合冻结容差。该条件适用范围见备注。
- **素材与出处**　算法设计（本地归档 `docs/ALGORITHM_DESIGN.md`） · FedStop 实现（本地归档 `docs/FEDSTOP_IMPLEMENTATION.md`） · FedEff 原文分析（本地归档 `docs/FEDEFF_PAPER_ANALYSIS.md`） · 数值哨兵逐张量 CSV（本地归档 `outputs/simulations/stage7a-final-20261201T062019Z-f4c2/sentinel_tensor_comparison.csv`）

## 05 B1 与 B2 在同一可行集合内排序

- **页面内容**　先验证资源与通信预算，再画两个并列排序框。B1 为冻结种子的随机顺序，B2 依据参与欠额优先。已成功纳入聚合才抵减欠额。
- **口播**　解释 RA 允许在外部约束内修正全员窗口，RB 则先筛可行客户端。B1/B2 的主对照固定 RB 可行性、M0 与 FedAvg。
- **关键数据**　注册 10 人，正式 B1/B2 完整机会固定 7 席。结构性不可行单列，条件参与率用 N/A。
- **素材与出处**　资源决策（本地归档 `docs/RESOURCE_FEASIBILITY_IMPLEMENTATION.md`） · 参与与欠额（本地归档 `docs/PARTICIPATION_FAIRNESS_IMPLEMENTATION.md`） · 派发一致性 CSV（本地归档 `outputs/analysis/stage7b3d/dispatch_equivalence.csv`）

## 06 正式矩阵与验证端点

- **页面内容**　表格列 7B-1 静态 35 次、7B-2 Label Skew A/B 各 10 次、7B-3C A IID 10 次。区分完整运行和 FedEff-Capped 协议终止。用第二行写 7B-1 时间端点、7B-2 两个资源事件窗、7B-3C 机会 79。
- **口播**　CIFAR-10 官方训练集内部取 5,000/1,000 图，10 个分区等量。IID 与 Label Skew α=0.5 共享有序验证数据。说明五个种子有源图重叠。
- **关键数据**　7211、7213、7219、7229、7237。每臂最多 100 个机会、90 GB 硬预算。完整 B1/B2 每机会 560 次 SGD 更新。
- **素材与出处**　[正式配置](../../../configs/stage7/formal.yaml) · 动态正式报告（本地归档 `docs/STAGE7B2_REPORT.md`） · 批准预注册（本地归档 `docs/STAGE7B3B_PREREGISTRATION_APPROVED.md`） · 索引重叠 CSV（本地归档 `outputs/simulations/stage7a-final-20261201T062019Z-f4c2/index_overlap_pairs.csv`）

## 07 静态强异构下的不同预算比较

- **页面内容**　主图 F01。若讲台分辨率允许，辅图 F02 同页并放，否则移至附录 15。说明比较点取预算内最后完整聚合。
- **口播**　FedEff-Capped 初始化后保留右截尾。全员与 RB 在同模拟时间可完成不同数量的聚合，两者的同时间与同通信预算排序不同。
- **关键数据**　1,500 秒时 B1/B2 约 42.42%/42.14%，FedAvg 38.30%。30 GB 时 B1/B2 约 41.98%/41.84%，FedAvg 44.76%。FedEff-Capped 五次协议终止。
- **素材与出处**　F01 预算时间曲线（本地归档 `outputs/presentation/stage8/figures/F01_accuracy_time.png`） · F02 通信曲线（本地归档 `outputs/presentation/stage8/figures/F02_accuracy_communication.png`） · 静态审计（本地归档 `docs/STAGE7B1A_ANALYSIS_AUDIT.md`） · 端点 CSV（本地归档 `outputs/analysis/stage7b1a-20261204-cf75/efficiency_endpoints.csv`）

## 08 静态排序缩短连续未选

- **页面内容**　F04 为主要展品，下方另列静态主指标 B2−B1。F03 可用于讲解五个种子差值或答疑。
- **口播**　客户端 8、9 在全部机会均不可行。参与欠额排序只能改善已经可行者的安排。
- **关键数据**　八个可行客户端的最长连续可行未选均值从 3.2 降至 1.0 次。1,500 秒 Accuracy 均差 −0.28 pp，描述性 95% 区间 [−0.90, +0.28] pp。
- **素材与出处**　F04 静态公平性（本地归档 `outputs/presentation/stage8/figures/F04_b1_b2_fairness.png`） · F03 五对精度（本地归档 `outputs/presentation/stage8/figures/F03_primary_paired_accuracy.png`） · 静态审计（本地归档 `docs/STAGE7B1A_ANALYSIS_AUDIT.md`） · 原始参与 CSV 示例（本地归档 `outputs/experiments/stage7b1/20261201T115000Z-cf75/seed_7211/RB-B2-M0-AVG/participation.csv`）

## 09 资源恢复后 B2 优先纳入客户端 8、9

- **页面内容**　F05。把机会 60 圈为联合恢复边界，正文只写机会 60–79 的纳入次数与分母。
- **口播**　资源改变先打开资格，再由 B2 分配席位。解释图中柱高为每种子 20 个机会内的纳入均值。
- **关键数据**　可行人数 8→10。两种划分在五种子合计均为 B1 140/200、B2 200/200。
- **素材与出处**　F05 恢复纳入（本地归档 `outputs/presentation/stage8/figures/F05_05_recovered_client_coverage.png`） · 恢复客户端 CSV（本地归档 `outputs/analysis/stage7b3d/fairness_by_client.csv`） · 动态正式报告（本地归档 `docs/STAGE7B2_REPORT.md`）

## 10 短恢复窗口的覆盖与均匀性

- **页面内容**　F06。主讲 60–79 窗口，再指出全程口径。解释 Jain 约束纳入次数均匀，连续未选计最长可行空档。
- **口播**　七席固定。目标组的每种子平均纳入从 28 增至 40，客户端 0–7 则从 112 降至 100。
- **关键数据**　60–79 Jain 0.97337→0.95220，样本 CV 0.16796→0.23613，最长连续可行未选 4.2→1.0。全程 Jain 0.91755→0.94509。
- **素材与出处**　F06 按窗口公平性（本地归档 `outputs/presentation/stage8/figures/F06_04_window_fairness.png`） · 窗口公平性 CSV（本地归档 `outputs/analysis/stage7b3d/fairness_comparison.csv`） · 份额分解 CSV（本地归档 `outputs/analysis/stage7b3d/recovery_variance_decomposition.csv`）

## 11 非瓶颈上行提速未缩短同步轮时

- **页面内容**　F07。标明干预机会 25–59，折线表示全局轮时，堆叠柱只展示客户端 0 的部分路径。
- **口播**　客户端 0 上传更早完成，但它仍需等最长路径。最长路径来自当轮入选客户端 4–7。
- **关键数据**　上行 7.177505→5.525773 秒，等待 22.096583→23.748315 秒，轮时 37.125661 秒。可行 8 人、实际纳入 7 人。
- **素材与出处**　F07 链路和等待（本地归档 `outputs/presentation/stage8/figures/F07_06_non_bottleneck_uplink.png`） · 逐机会链路 CSV（本地归档 `outputs/experiments/stage7b2/release-20261204-rg/analysis/scenario_B_link_and_dispatch.csv`） · 综合正式审计（本地归档 `docs/STAGE7B3D_FINAL_ANALYSIS.md`）

## 12 机会 79 的跨划分交互

- **页面内容**　F08。注明唯一主要科学终点及统计公式“（IID B2−B1）减（Label Skew B2−B1）”。
- **口播**　两个划分的派发和纳入逐机会相同。图上点为五个种子的交互差，区间按种子成组重采样。
- **关键数据**　−1.60、+1.10、−0.60、+0.30、+0.60 pp。均值 −0.04 pp，样本标准差 1.07 pp，描述性 95% 区间 [−0.86, +0.74] pp。方向尚不稳定，未建立等效。
- **素材与出处**　F08 唯一主要终点（本地归档 `outputs/presentation/stage8/figures/F08_01_primary_interaction.png`） · 批准预注册（本地归档 `docs/STAGE7B3B_PREREGISTRATION_APPROVED.md`） · 机会 79 提交审计 CSV（本地归档 `outputs/analysis/stage7b3d/primary_endpoint_audit.csv`） · 五种子交互 CSV（本地归档 `outputs/analysis/stage7b3d/paired_interactions.csv`）

## 13 模型代价随窗口和指标变化

- **页面内容**　F09 主讲机会 79、95 Accuracy。F10 放于答疑或在同页留足可读宽度，展示 Loss、Macro-F1 和最差客户端。
- **口播**　A Label Skew 的机会 95 Accuracy 五种子均下降。A IID 的机会 95 差值方向不同。场景 B 两个确切机会都在干预后。次级指标不替换机会 79 的主比较。
- **关键数据**　机会 95 Accuracy 的 B2−B1 均值为 A Label Skew −1.46 pp、A IID −0.30 pp。静态和 B 在机会 79 缺少按客户端验证结果。
- **素材与出处**　F09 等机会 Accuracy（本地归档 `outputs/presentation/stage8/figures/F09_02_accuracy_exact_opportunities.png`） · F10 次级模型指标（本地归档 `outputs/presentation/stage8/figures/F10_03_secondary_paired_metrics.png`） · 模型逐种子 CSV（本地归档 `outputs/analysis/stage7b3d/model_paired_seed_differences.csv`）

## 14 六项假设与当前研究决策

- **页面内容**　H1 Supported、H2 Partially Supported、H3 Not Supported、H4 Supported、H5/H6 Inconclusive。结尾标明 7B-4 暂缓。
- **口播**　已观测的资源覆盖和轮时机制有明确边界。CIFAR-10 是课程代理任务，五种子源图有重叠。若继续估计资源场景是否调节交互，需要独立审批 B × IID × 两臂 × 五种子。
- **关键数据**　下一步若必要，为 10 次最小新增运行。当前不执行。
- **素材与出处**　假设结论 CSV（本地归档 `outputs/analysis/stage7b3d/hypothesis_conclusions.csv`） · 7B-4 决策备忘录（本地归档 `docs/STAGE7B4_DECISION_MEMO.md`）

## 15 附录 四种设置的完整 Accuracy 轨迹

- **页面内容**　F11，必要时配 F02。用备注解释均值曲线和样本标准差阴影。
- **口播**　各设置保留独立轨迹。图中阴影是种子样本标准差，非置信区间。A 的 60 为恢复线，B 阴影为干预期。
- **关键数据**　B1/B2 各臂 100 个完整机会与 56,000 次 SGD 步。共同预算口径下取末次完整聚合。
- **素材与出处**　F11 四设置轨迹（本地归档 `outputs/presentation/stage8/figures/F11_07_accuracy_trajectories.png`） · 端点与工作量 CSV（本地归档 `outputs/analysis/stage7b3d/model_comparison.csv`） · [全部图源](FIGURE_SOURCES.md)

## 16 附录 MB-Observe 的计量

- **页面内容**　F12。区分独占墙钟、CPU 提交和 CUDA 累加等计时口径。
- **口播**　RA 与其 MB-Observe 配对的模型指纹一致，预算超限显示监测预留仍待校准。自然非正收益覆盖不足，MB-GainStop 不进入正式性能排名。
- **关键数据**　监测预留超限 232/5,000，占 4.64%。该计数对应正式 7B-1 RA 配对。
- **素材与出处**　F12 监测计时（本地归档 `outputs/presentation/stage8/figures/F12_ra_mb_monitoring_cost.png`） · 监测 CSV（本地归档 `outputs/analysis/stage7b1a-20261204-cf75/monitoring_costs.csv`） · 停止诊断（本地归档 `docs/STAGE6B3B_REPORT.md`）
