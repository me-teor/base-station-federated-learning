# 面向动态异构边缘网络的通信基站巡检图像联邦学习

本项目研究同步联邦学习在客户端通信、算力和数据分布异构时，如何分配本地训练量、筛选可行客户端，并减少可行客户端长期未被纳入的情况。课程实验用 CIFAR-10 作为通用图像代理，采用 CIFAR 版 ResNet18。详细实验口径、结果与证据出处见 [最终研究报告](docs/FINAL_COURSE_RESEARCH_REPORT.md)。

## 系统架构

服务端按机会冻结资源快照，检查可行性并派发当前全局模型。客户端用该版本初始化本地模型和优化器，完成训练后上传更新。服务端在同步屏障后聚合有效更新，登记模型版本、参与状态和传输成本，并用独立验证集评估。仿真以并行客户端路径的最大完成时间计量同步成本。模拟时间与实际串行运行的墙钟时间分别记录。

| 目录 | 职责 |
| --- | --- |
| `src/base_station_fl/{data,models,clients,server}/` | 数据划分、模型、客户端工作和服务端评估 |
| `src/base_station_fl/{algorithms,simulator}/` | 联邦聚合、资源可行性与同步时延仿真 |
| `src/base_station_fl/` | 命令行、调度、实验运行器、事务和授权验证 |
| `configs/`、`experiments/`、`scripts/` | YAML 配置、实验入口和自检 |
| `tools/`、`tests/` | 离线结果分析及单元测试 |

## 算法设计

- **FedAvg** 按样本数聚合客户端模型，**FedNova** 根据实际本地 SGD 步数归一化更新。
- **FedEff** 根据通信与计算资源估计预算，为客户端分配本地 Epoch。**FedStop** 使用已观察到的损失下降与模型漂移估计下一 Epoch 的净收益。
- **Proposed Candidate** 先应用截止时间和通信预算约束。B1 在可行集合中使用可复现的随机排序，B2 按可行条件下的参与欠账确定优先级。两者在正式对照中使用相同资源轨迹和预算。 [论文与数据索引](references/README.md)

## 实验设置与结果

正式矩阵使用 5 个配对种子，每种划分包含 10 名注册客户端各 500 张训练图和 1,000 张互斥 pooled 验证图。对照包括静态强异构、A 场景联合资源恢复以及 B 场景非瓶颈上行改善。A 场景另比较 IID 与 Dirichlet Label Skew（α=0.5）。配对共用初始模型和有序验证集，正式训练参数见 [冻结配置](configs/stage7/formal.yaml)。

| 观测 | 正式结果 |
| --- | --- |
| A 场景恢复后，机会 60–79 的客户端 8、9 | B1 成功纳入 140/200，B2 为 200/200。两种数据划分一致 |
| A 场景同期的参与分布 | Jain 指数由 0.97337 降至 0.95220，最长连续可行未选由 4.2 次降至 1.0 次 |
| B 场景非瓶颈客户端提速 | 该客户端上行时间减少约 23.01%，同步轮时维持 37.125661 秒 |
| A 场景机会 79 的跨划分准确率交互 | 均值 −0.04 个百分点，描述性 95% Bootstrap 区间 [−0.86, +0.74] |

### 研究局限

CIFAR-10 代理无法验证真实巡检数据上的效果。独立链路仿真省略共享带宽、排队、TCP 重传和随机丢包。五个种子的区间仅作描述性分析，无法建立等效。B 场景缺少 IID 对照，A 场景的联合恢复也无法分辨单项资源的独立贡献。

## 安装与安全自检

Python 需为 3.10 或以上。以下为 Windows PowerShell 示例。Linux 可改用 `.venv/bin/python`。macOS 使用相同的 Python 路径，并从默认发行源安装匹配的 PyTorch 和 torchvision。Windows 克隆时可加 `--config core.autocrlf=false`，以保留受哈希校验文件的 LF 字节。

```powershell
python -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -e ".[ml,plots]"
& $python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
& $python -m pip check
```

安装 CPU 版 PyTorch 可覆盖本仓库的安全自检。历史 CUDA 环境和离线分析格式见 [环境与运行说明](docs/ENVIRONMENT.md)。

```powershell
& $python -m base_station_fl --help
& $python -m base_station_fl run --config configs/iid.yaml --dry-run --show-config
& $python experiments/run.py run --config configs/stage2/a_synthetic.yaml --dry-run
& $python -m base_station_fl simulate --config configs/stage4/a_identical.yaml
.\scripts\check.ps1 -Python $python
```

`base-station-fl`、`python -m base_station_fl` 和 `python experiments/run.py` 提供同一套命令。仿真使用合成工作量，输出默认写入本地 `outputs/`。测试通过标准库 `unittest` 运行。自检选取经审阅的配置、逻辑、事务、授权与分析用例，使用合成夹具及临时目录。

## 本地归档与离线分析

原始数据本地位于 `data/raw/cifar10/`。正式运行、分析表、审核图和授权材料保存在本地 `outputs/`、`docs/` 或受保护目录中，具体归档出处见 [最终研究报告](docs/FINAL_COURSE_RESEARCH_REPORT.md)、[答辩提纲](outputs/presentation/stage8/PPT_OUTLINE.md) 和 [图表来源](outputs/presentation/stage8/FIGURE_SOURCES.md)。这些归档材料不可随课程仓库公开。冻结配置或历史回放配置中的归档路径用于核验既有记录。正式运行入口仍要求原有的冻结输入、授权及运行条件。

持有本地归档时，可用汇总表重算配对统计。将参数指向自己的归档位置，并为结果指定一个新目录。

```powershell
$endpointCsv = "outputs/analysis/stage7b3d/model_comparison.csv"
& $python tools/analyze_final_results.py --endpoints $endpointCsv --output-dir "outputs/final-analysis" --plot
```
