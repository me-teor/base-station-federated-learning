# 面向动态异构边缘网络的通信基站巡检图像联邦学习自适应训练间隔优化研究

> 发布版保留研究结果与出处。标为“本地归档”的路径相对原项目根目录，所指原始运行记录、过程文档和图表不可随课程仓库公开。

## 摘要

本项目以 CIFAR-10 图像分类作为通信基站巡检任务的实验代理，研究同步联邦学习中本地训练量、通信预算与客户端参与公平性的关系。项目在同一系统内实现 FedAvg、FedNova、FedStop 和 FedEff，并对比可行集合内的种子随机排序 B1 与参与欠额轮换 B2。正式实验处理 65 次授权运行，其中 60 次完成 100 个机会，5 次 FedEff-Capped 在初始化后因预算不可行而按协议终止。

场景 A 联合资源恢复后，机会 60–79 内，客户端 8、9 的成功纳入从 B1 的 140/200 提高至 B2 的 200/200，IID 与 Label Skew 两种划分的结果一致。同期十名可行客户端的 Jain 指数由 0.97337 降至 0.95220，最长连续可行未选则由 4.2 次降至 1.0 次。场景 B 中，非瓶颈客户端上行时间下降约 23.01%，但新节省的传输时间转化为同步等待，轮时仍为 37.125661 秒。机会 79 的 pooled Accuracy 跨划分交互均值为 −0.04 个百分点，描述性 95% Bootstrap 区间为 [−0.86, +0.74]。五个种子未显示稳定方向，也没有建立等效。 静态实验审计（本地归档 `docs/STAGE7B1A_ANALYSIS_AUDIT.md`） · 动态实验报告（本地归档 `docs/STAGE7B2_REPORT.md`） · 跨划分审计（本地归档 `docs/STAGE7B3D_FINAL_ANALYSIS.md`） · 逐种子交互 CSV（本地归档 `outputs/analysis/stage7b3d/paired_interactions.csv`）

## 1. 研究背景与问题

基站巡检图像可以留在所属站点或边缘节点，由各站执行本地训练。中心服务端只接收模型更新。各客户端的类别构成、算力和传输速率可能不同。增加本地 Epoch 会改变两次模型传输之间的训练量，也会改变同步等待和局部模型漂移。在同步设置中，每个完成传输的客户端每轮仍只上传一次模型。 立项与实验范围（本地归档 `docs/PROJECT_PLAN.md`） · 实验设计（本地归档 `docs/EXPERIMENT_DESIGN.md`）

| 问题 | 本项目如何检验 | 可回答的边界 |
| --- | --- | --- |
| RQ1 固定本地 Epoch 在异构环境下有何效率代价 | 按等模拟时间、等通信量和实际 SGD 工作量读结果 | 比较模拟路径与同步屏障，实际运营商时延未知 |
| RQ2 增加本地训练量如何影响 Non-IID 下的局部漂移与收敛 | 开发实验记录本地漂移和净收益，正式实验用等量 IID 与 Label Skew 做配对 | 当前正式划分对照固定 B1/B2 工作量，无法识别普遍的 Epoch 剂量效应 |
| RQ3 资源预算与训练收益能否用于自适应训练 | 比较可行性策略、参与排序和监测对照 | 正式证据集中于资源可行性与排序。收益早停的自然非正样本不足 |

## 2. 相关研究与方法演进

FedAvg 由本地训练和服务器模型平均组成。FedProx 通过相对轮初全局模型的近端项应对异构，是本项目的方法参照。FedNova 将客户端更新归一化以处理本地更新步数不一致。FedEff 从服务器侧按计算和通信状态给出本地 Epoch 预算。FedStop 则从客户端侧比较下一 Epoch 的预期损失改善与平方漂移代价。本项目继承这些已发表或已公开的方法，并另外研究可行客户端集合内的参与排序。 [FedAvg 原论文](https://proceedings.mlr.press/v54/mcmahan17a.html) · [FedProx 原论文](https://arxiv.org/abs/1812.06127) · [FedNova 原论文](https://arxiv.org/abs/2007.07481) · [FedEff 原论文](https://www.nature.com/articles/s41598-025-22672-1) · [FedStop arXiv v1](https://arxiv.org/html/2610.21832v1)

## 3. 同步联邦学习系统

每个机会冻结资源快照。服务端先判断客户端可行性并决定派发，随后发出当前全局模型。客户端从同一轮全局状态初始化本地模型和优化器，在本地训练后完成上传。服务器在同步屏障后聚合有效更新，更新模型版本、通信账本和参与状态，并用冻结的独立验证集评估。机会编号、发生模型传输的通信轮编号、完整聚合次数和成功上传次数分别计量。无派发的机会记录原因或空等，避免虚构更新及字节数。正式动态实验使用 SQLite 事务绑定机会和模型版本，并用检查点 SHA-256 支持归档核验。 候选闭环与账本（本地归档 `docs/CANDIDATE_IMPLEMENTATION.md`） · 参与状态实现（本地归档 `docs/PARTICIPATION_FAIRNESS_IMPLEMENTATION.md`） · 正式运行器事务（本地归档 `docs/STAGE7B2_PF3_REPORT.md`）

## 4. 通信与计算模型

对方向模型负载 M（字节）和有效速率 R（Mbps），传输时间为 `8M / (R × 10⁶) + 固定时延`。当前 CIFAR-ResNet18 的完整张量负载按 `state_dict` 实测为 44,734,408 字节，包含参数和缓冲区。正式 B1/B2 每个机会有 7 次完整下载和 7 次完整上传，因此每个成功机会记录 626,281,712 字节。字节按模型传输事件计量，另有显式的控制数据字段。 模型与通信计量（本地归档 `docs/NETWORK_MODEL.md`） · 静态代表原始通信 CSV（本地归档 `outputs/experiments/stage7b1/20261201T115000Z-cf75/seed_7211/RB-B1-M0-AVG/communication_ledger.csv`） · 动态代表原始通信 CSV（本地归档 `outputs/experiments/stage7b2/release-20261204-rg/A/seed_7211/RB-B1-M0-AVG/communication.csv`）

正式仿真的计算时间由实际 SGD 步数、参考秒数/步、计算档位与竞争负载估计，必要时加入独立的监测时间。客户端路径依次包含下行、计算和上行。同步总时长取并行客户端路径的最大值，加聚合和显式控制开销。各客户端等待为最长路径与自身完成时间之差，已经包含在同步屏障中。单张 RTX 4060 Laptop GPU 串行训练产生真实墙钟，和模拟时间分别记录。仿真按独立链路推进，未建模共享带宽、排队、TCP 重传或随机丢包。 计算模型（本地归档 `docs/COMPUTATION_MODEL.md`） · [正式冻结参数](../configs/stage7/formal.yaml)

## 5. 基线和本地训练方法

| 方法 | 更新规则及项目实现 | 实验证据 |
| --- | --- | --- |
| FedAvg | 服务端按样本数权重 pᵢ = nᵢ / Σ nⱼ 平均客户端模型。固定 E3 为正式基线 | 算法实现（本地归档 `docs/ALGORITHM_DESIGN.md`） · 静态 FedAvg 代表原始 CSV（本地归档 `outputs/experiments/stage7b1/20261201T115000Z-cf75/seed_7211/FedAvg/opportunities.csv`） |
| FedNova | 在固定学习率、无动量普通 SGD 下，以实际步数 τᵢ 归一化本地增量。服务端步长尺度为 τ̄ = Σ pᵢτᵢ，更新增量为 τ̄ Σ pᵢ(wᵢ−w)/τᵢ | 实现说明（本地归档 `docs/FEDNOVA_IMPLEMENTATION.md`） · 阶段 3A 原始客户端 CSV（本地归档 `outputs/logs/stage3a-cifar-fednova-s42-20261129T175004Z-0f480c79/clients.csv`） |
| FedStop | 用已观测的局部损失下降和平方漂移增量估计下一 Epoch 净收益，预测为正且未达到上限时继续。项目复现采用步数归一化聚合 | 实现说明（本地归档 `docs/FEDSTOP_IMPLEMENTATION.md`） · 逐 Epoch 原始 CSV（本地归档 `outputs/logs/stage3b-cifar-fedstop-emax5-s42-20261129T182007Z-0332069e/fedstop_epochs.csv`） |
| FedEff | 服务端按初始化测得的平均单 Epoch 时间、平均双向传输时间及 EDF 估计轮窗 ERT。用轮窗减客户端双向通信成本后计算可用 Epoch。项目的 FedEff-Capped 加入 5 Epoch 上限及显式不可行处理 | 论文复现（本地归档 `docs/FEDEFF_PAPER_ANALYSIS.md`） · 阶段 5B 调度原始 CSV（本地归档 `outputs/logs/stage5b-fedeff-static-s42-20261130T061851Z-eb9ee436/scheduler_decisions.csv`） |

浮点 BatchNorm 缓冲区按样本数平均，整数计数器取最大值。FedNova 的归一化作用于可训练参数增量。同样本、同批次、同 48 步的 E3 数值哨兵中，FedAvg 与 FedNova 的最大可训练张量绝对差为 2.38×10⁻⁷，符合预定容差，所以固定 E3 FedNova 保留为哨兵。正式异构组合同时变更 MB 观测与聚合规则，其结果不足以拆出 FedNova 的独立因果效应。 数值哨兵（本地归档 `docs/STAGE7A_FINAL_REVIEW.md`） · 逐张量 CSV（本地归档 `outputs/simulations/stage7a-final-20261201T062019Z-f4c2/sentinel_tensor_comparison.csv`） · 组合臂审计（本地归档 `docs/STAGE7B1A_ANALYSIS_AUDIT.md`）

## 6. Proposed Candidate 与 B1/B2

两种可行性策略都先计入下载、训练、上传和必要监测。RA 在外部预算允许时提升路径窗口以容纳全员至少一 Epoch。RB 保持原窗口，只派发可满足时间、字节和最低人数约束的客户端。排序只能作用于同一可行集合，欠额再高也不能让资源不可行的客户端进入派发。动态正式协议还要求每个完整机会恰好七人。 资源可行性决策（本地归档 `docs/RESOURCE_FEASIBILITY_IMPLEMENTATION.md`） · 动态实验协议（本地归档 `docs/STAGE7B2_FINAL_EXPERIMENT_PROTOCOL.md`）

B1 以冻结种子生成可行客户端的随机顺序。B2 优先安排参与欠额较高的可行客户端，并以成功上传历史和可复现规则处理平局。欠额按 `max(0, 旧欠额 + 目标参与比例 − 成功纳入指示量)` 更新，欠额归零后的超额参与不积累未来信用。两种排序使用同样的可行性、样本加权和预算规则。正式 A/B、IID 配对均使用 M0 和 FedAvg。 欠额与纳入语义（本地归档 `docs/PARTICIPATION_FAIRNESS_IMPLEMENTATION.md`） · 逐机会派发一致性 CSV（本地归档 `outputs/analysis/stage7b3d/dispatch_equivalence.csv`）

## 7. 实验设置与数据划分

正式数据来自 CIFAR-10 官方训练集内的互斥子集。每个正式种子取 5,000 张训练图和 1,000 张 pooled 验证图，10 名注册客户端各 500 张训练图。IID 平衡标签与样本量，Dirichlet Label Skew 使用 α=0.5 调整标签构成并维持等量。开发阶段还区分 Quantity Skew 与 Joint Skew，其中早期无配额约束的按类 Dirichlet 结果保留为 Joint Skew。正式对照不使用官方测试集。CIFAR-10 是通用图像代理，项目未观测真实通信基站巡检数据。 [CIFAR-10 官方说明](https://www.cs.toronto.edu/~kriz/cifar.html) · 划分设计（本地归档 `docs/EXPERIMENT_DESIGN.md`） · 索引交集 CSV（本地归档 `outputs/simulations/stage7a-final-20261201T062019Z-f4c2/index_overlap_pairs.csv`）

CIFAR-ResNet18 有 11,173,962 个可训练参数。正式设置为 Batch Size 32，普通 SGD 学习率 0.01，无动量和权重衰减，保留余批，最大 5 Epoch。种子为 7211、7213、7219、7229、7237，配对共用初始模型和有序验证索引。每臂最多 100 个预定机会，通信硬预算 90 GB。完整 B1/B2 对照每机会七人、每人 80 步，共 560 步，每臂合计 56,000 步。训练和验证源图在种子间部分重叠，统计单位为五个配对随机化重复。 模型测量（本地归档 `docs/STAGE2_REPORT.md`） · [正式配置](../configs/stage7/formal.yaml) · 样本重叠审计（本地归档 `docs/STAGE7A_FINAL_REVIEW.md`）

## 8. 7B-1 静态强异构实验

强异构 × Label Skew 的七臂、五种子共 35 次运行。30 次完成 100 个机会。5 次 FedEff-Capped 在初始化后协议终止，原因是 44 秒 ERT 无法容纳全员最低约 125.796 秒的路径窗。五次均在 25% 目标上右截尾，保留不可行原因及末次观测。 静态正式报告（本地归档 `docs/STAGE7B1_REPORT.md`） · 静态复核（本地归档 `docs/STAGE7B1A_ANALYSIS_AUDIT.md`） · FedEff-Capped 机会原始 CSV（本地归档 `outputs/experiments/stage7b1/20261201T115000Z-cf75/seed_7211/FedEff-Capped/opportunities.csv`） · 右截尾和端点 CSV（本地归档 `outputs/analysis/stage7b1a-20261204-cf75/efficiency_endpoints.csv`）

1,500 模拟秒主比较取最后完整聚合。B1 与 B2 的五对实际均落在机会 40、约 1,485.026 秒、累计 25.05 GB。B1 为 42.42%，B2 为 42.14%。B2−B1 为 −0.28 ± 0.72 个百分点，描述性 95% 区间 [−0.90, +0.28]。同一时间端点 RB 组平均精度高于 FedAvg，30 GB 端点比较则由 FedAvg 领先。此处全员臂与 RB 的参与数和工作量有差别，不能将比较单独归因于排序。七臂结果附各端点的实际机会、步数和预算口径。 静态复核（本地归档 `docs/STAGE7B1A_ANALYSIS_AUDIT.md`） · B1 原始机会 CSV（本地归档 `outputs/experiments/stage7b1/20261201T115000Z-cf75/seed_7211/RB-B1-M0-AVG/opportunities.csv`） · B2 原始机会 CSV（本地归档 `outputs/experiments/stage7b1/20261201T115000Z-cf75/seed_7211/RB-B2-M0-AVG/opportunities.csv`） · 五种子差值 CSV（本地归档 `outputs/analysis/stage7b1a-20261204-cf75/primary_paired_seeds.csv`）

8、9 在两个排序的全部 100 个机会均不可行。对其余八名客户，B2 将种子级最长连续可行未选的平均值从 3.2 降为 1.0 次，Jain 从 0.99864 增至 0.99911。客户端 8、9 的条件参与率保留 N/A。另一个五种子配对中，RA-MB-Observe-AVG 与 RA-M0-AVG 的 100 个全局状态在每种子均一致，但 5,000 条预算记录仍有 232 条超出监测预留，预算状态保留 preliminary。 静态公平性与监测审计（本地归档 `docs/STAGE7B1A_ANALYSIS_AUDIT.md`） · 原始参与 CSV（本地归档 `outputs/experiments/stage7b1/20261201T115000Z-cf75/seed_7211/RB-B2-M0-AVG/participation.csv`） · 监测汇总 CSV（本地归档 `outputs/analysis/stage7b1a-20261204-cf75/monitoring_costs.csv`）

## 9. 7B-2 动态资源实验

20 次 Label Skew 正式运行全部通过五种子配对。A 和 B 各有两臂、五个种子，其他条件固定。1,500 秒和 30 GB 的实际位置分别为机会 40、47。对 A，这两个点都在恢复前。对 B，它们都处在干预窗口内。A 的 2,500 秒和 60 GB 则分别落在机会 79、95，属于恢复后的证据。 动态正式报告（本地归档 `docs/STAGE7B2_REPORT.md`） · 正式端点 CSV（本地归档 `outputs/experiments/stage7b2/release-20261204-rg/analysis/endpoint_results.csv`） · A 代表实际通信 CSV（本地归档 `outputs/experiments/stage7b2/release-20261204-rg/A/seed_7211/RB-B2-M0-AVG/communication.csv`）

**A 联合资源恢复。** 机会 25 降低客户端 9 上行，机会 60 同时改善客户端 4–9 的上行、下行和计算，恢复客户端 8、9 的可行性。恢复早期 B2 增加目标客户端纳入，七席总量不变，使短窗口的组间纳入差扩大。机会 60–79 的 Jain 由 0.97337 降至 0.95220，样本 CV 由 0.16796 升至 0.23613，最长连续可行未选却由 4.2 降至 1.0 次。全程 Jain 从 0.91755 增至 0.94509。A 的 2,500 秒与 60 GB Accuracy 均差分别为 −0.32、−1.46 个百分点，按原描述性非劣效判据均未达门槛。 逐客户端公平性 CSV（本地归档 `outputs/experiments/stage7b2/release-20261204-rg/analysis/client_fairness.csv`） · 固定预算配对 CSV（本地归档 `outputs/experiments/stage7b2/release-20261204-rg/analysis/paired_seed_differences.csv`） · 公平性分解（本地归档 `docs/STAGE7B2A_CROSS_STAGE_ANALYSIS.md`） · A 代表原始事件（本地归档 `outputs/experiments/stage7b2/release-20261204-rg/A/seed_7211/RB-B2-M0-AVG/events.jsonl`）

**B 非瓶颈上行改善。** 机会 25–59 客户端 0 的上行配置从 50 提至 65 Mbps。已派发情况下其上行耗时由 7.177505 降至 5.525773 秒，等待由 22.096583 增至 23.748315 秒。临界完成路径仍由当轮入选的客户端 4–7 中的最慢路径决定，模拟轮时保持 37.125661 秒。可行人数仍为 8，每轮成功纳入仍为 7。该实验显示局部链路提速并未扩大已观测的可行集合，也未缩短同步轮时。 B 逐机会链路与派发 CSV（本地归档 `outputs/experiments/stage7b2/release-20261204-rg/analysis/scenario_B_link_and_dispatch.csv`） · B 代表实际通信 CSV（本地归档 `outputs/experiments/stage7b2/release-20261204-rg/B/seed_7211/RB-B1-M0-AVG/communication.csv`） · 临界路径分析（本地归档 `docs/STAGE7B2A_CROSS_STAGE_ANALYSIS.md`）

## 10. 7B-3C IID 与 Label Skew 的配对交互

场景 A 新增 10 次 IID 正式运行，与已有 10 次 Label Skew 对照保持同种子、同模型初始状态、同训练源图池、同有序 pooled 验证集和同资源轨迹。两种划分的可行集合、有序派发、聚合纳入、实际步数和通信字节逐机会一致。机会 79 是唯一主要科学终点。按 `(IID B2−B1)−(Label Skew B2−B1)` 计算五种子交互。以种子为重采样单位，Bootstrap 10,000 次，随机种子 7319。 批准预注册（本地归档 `docs/STAGE7B3B_PREREGISTRATION_APPROVED.md`） · IID 原正式结果（本地归档 `outputs/analysis/stage7b3c-iid-a-v1/STAGE7B3C_INTERACTION_REPORT.md`） · 独立审计（本地归档 `docs/STAGE7B3D_FINAL_ANALYSIS.md`）

| 种子 | IID B2−B1（pp） | Label Skew B2−B1（pp） | 交互（pp） |
| --- | ---: | ---: | ---: |
| 7211 | −1.20 | +0.40 | −1.60 |
| 7213 | −0.70 | −1.80 | +1.10 |
| 7219 | +0.50 | +1.10 | −0.60 |
| 7229 | −1.50 | −1.80 | +0.30 |
| 7237 | +1.10 | +0.50 | +0.60 |

交互为 **−0.04 ± 1.07 pp**，对应描述性 95% 区间 **[−0.86, +0.74] pp**。次级机会 95 的交互为 +1.16 ± 1.45 pp，仍按次级结果解释。两种划分在机会 60–79 的目标客户端成功纳入分别都是 B1 140/200、B2 200/200。相同派发可以结合不同分片产生不同局部梯度，本实验未识别出稳定方向或建立等效。历史场景内 −1.00 pp 门槛不用于该交互。 主要终点原始提交审计 CSV（本地归档 `outputs/analysis/stage7b3d/primary_endpoint_audit.csv`） · 配对结果 CSV（本地归档 `outputs/analysis/stage7b3d/paired_interactions.csv`） · IID 代表实际通信 CSV（本地归档 `outputs/experiments/stage7b3b-iid-a-v1/release-7b3c-iid-a/seed_7211/RB-B2-M0-AVG/communication.csv`） · 同臂原始 SQLite（本地归档 `outputs/experiments/stage7b3b-iid-a-v1/release-7b3c-iid-a/seed_7211/RB-B2-M0-AVG/run.sqlite3`） · 次级模型 CSV（本地归档 `outputs/analysis/stage7b3d/model_paired_summary.csv`）

## 11. 主要发现与假设判定

| 假设 | 结论 | 证据 |
| --- | --- | --- |
| H1 资源恢复提高目标客户端覆盖 | Supported | 场景 A 恢复后两种划分均观察到 B2 提高 8、9 的纳入 |
| H2 B2 提升动态参与公平性 | Partially Supported | 缩短连续未选，部分恢复窗口 Jain 与 CV 变差 |
| H3 B2 在各场景和端点均具有模型非劣效 | Not Supported | 历史门槛结论依赖预算窗口，部分端点 Accuracy、Loss 或 Macro-F1 有代价 |
| H4 B 的非瓶颈上行改善增加同步余量 | Supported | 上行节省转为同步等待，轮时不变 |
| H5 资源场景调节划分与调度的交互 | Inconclusive | IID 条件只在 A 完成 |
| H6 A 中划分改变机会 79 的平均模型响应 | Inconclusive | 种子方向不一致，描述性区间跨零 |

资源模型决定谁可以参与，排序在可行集合内改变谁先参与。课程汇报同时呈现目标客户端覆盖、全体参与分布、同步轮时和模型指标，保留各自的分母、时间窗口及工作量依据。 机器可读假设表（本地归档 `outputs/analysis/stage7b3d/hypothesis_conclusions.csv`） · 公平性 CSV（本地归档 `outputs/analysis/stage7b3d/fairness_comparison.csv`） · 跨阶段综合结论（本地归档 `docs/STAGE7B3D_FINAL_ANALYSIS.md`）

## 12. 研究局限性

- 五个种子为共享源图池的配对随机化重复。源图重叠限制置信区间的外推，未设立跨划分等效界值。
- 资源档位和链路时间是仿真设定。场景 A 同时改变通信与计算，不能单独估计某个资源组件的效果。场景 B 只有 Label Skew，缺少对应 IID 因子。
- 静态与 B 在干预前已出现模型状态分叉，不能将其跨场景模型差归因于上行改善。不同参与人数与 SGD 步数也会改变预算曲线。
- FedStop 的开发实验中额外监测占本地计算时间 41.4%。此数值仅属于该小规模对照。MB 正式监测预算仍为 preliminary，早停诊断未观测自然非正净收益，MB-GainStop 未进入正式排名。
- 静态和场景 B 的确切机会 79 缺少按客户端的验证归档。项目保留缺失。7B-1 原进程曾挂起与恢复，相关 RNG 连续性标为 partially verifiable。 分阶段局限（本地归档 `docs/STAGE7B3D_FINAL_ANALYSIS.md`） · FedStop 开发报告（本地归档 `docs/STAGE3B_REPORT.md`） · FedStop 原始客户端 CSV（本地归档 `outputs/logs/stage3b-cifar-fedstop-emax5-s42-20261129T182007Z-0332069e/clients.csv`） · 自然收益诊断 CSV（本地归档 `outputs/simulations/stage6b3b-20261130T155240Z-d204/natural_gain_coverage.csv`） · 恢复审计（本地归档 `docs/STAGE7B1_RESUME_REPORT.md`）

## 13. 后续工作与交付

先用既有账本分析不同恢复窗口、可行覆盖和份额方差，并用冻结标签计数探索纳入名单与训练标签混合的关系。当前建议暂缓 7B-4。若后续研究明确要求估计资源场景对划分交互的调节，最小新增对照为场景 B × IID × B1/B2 × 五种子，共 10 次，另行冻结并审批。更大样本、独立源图与真实基站巡检数据需要单独设计。 7B-4 决策备忘录（本地归档 `docs/STAGE7B4_DECISION_MEMO.md`）

课程发布包含 [逐页答辩提纲](../outputs/presentation/stage8/PPT_OUTLINE.md) 和 [正式图表来源](../outputs/presentation/stage8/FIGURE_SOURCES.md)。审核图表的原字节副本、历史 CSV、SQLite 和检查点保留在本地归档。冻结配置中的 `formal_training_authorized` 为 `false`。 PPT 素材与来源（本地归档 `outputs/presentation/stage8/README.md`） · 文件完整性（本地归档 `outputs/presentation/stage8/provenance/integrity.json`）
