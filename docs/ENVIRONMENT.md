# 环境与运行说明

## 软件依赖

项目元数据声明 Python 3.10 及以上，核心依赖为 PyYAML。可选依赖组 `ml` 和 `plots` 分别安装 NumPy 和 Matplotlib。训练、模型仿真与部分测试需要匹配的 PyTorch 和 torchvision，通过对应的官方 CPU 或 CUDA 软件源安装。课程正式实验记录使用 Python 3.10.18、PyTorch 2.7.1+cu128、torchvision 0.22.1+cu128、NumPy 2.1.2、PyYAML 6.0.2，单张 RTX 4060 Laptop GPU 串行模拟客户端。发布验证使用 CPU 环境。 [PyTorch 版本安装说明](https://pytorch.org/get-started/previous-versions/)

## 无训练验证

从仓库根目录执行 [README 的安装和自检命令](../README.md#安装与安全自检)。`run --dry-run` 加载并校验配置后退出。分析仿真示例使用配置中的合成 SGD 步数和未训练模型的负载大小，生成本地模拟记录。`scripts/check.ps1` 使用标准库 unittest，只选择无需训练的数据、配置、资源、门禁和统计测试。需要验证单个测试文件时，可用 `python -m unittest discover -s tests -p test_config.py -v`。

YAML 的 `extends` 相对当前文件解析，项目内数据和输出位置通常相对仓库根目录。部分研究工具会按对应配置实现解析相对路径。`configs/stage4/replay_fedstop.yaml` 和开放式分析配置需要本地历史记录。带 `data/raw/cifar10` 的运行配置需要本地数据，一部分开发配置允许显式下载。正式冻结 YAML 还引用本地索引、校准结果、试点统计和归档核验材料。这些引用用于原实验的可追溯性。详见 [最终研究报告](FINAL_COURSE_RESEARCH_REPORT.md)。

## 正式运行与本机确认

历史 7B-1 和 7B-2 的正式入口从实际冻结配置、运行范围及输出位置生成规范化的授权载荷。载荷绑定 Git 提交、当前 Python 源码摘要及所需的冻结配置和清单哈希。运行前在本机 Windows 控制台展示完整载荷、摘要和一次性随机值，由负责人检查后亲自输入屏幕上的精确语句。重定向控制台、缺失确认、错误确认和载荷变化均会终止运行。旧版 YAML/JSON 授权声明及其命令行参数已退出这两个启动入口。7B-1 使用 `--config` 和 `--output-dir`。7B-2 使用 `--experiment-id` 和 `--release-manifest`，后者仅提供运行环境及源码完整性资料。

GPU 互斥锁内完成载荷复核，并在受 Windows 权限保护的本地 SQLite 账本中原子记录 `operator_confirmed` 和 `consumed`。确认消费完成后才读取正式训练输入、创建写入器。7B-2 恢复新机制下的中断运行时，需要同一载荷的新确认。旧运行目录保留为历史归档，不可由新机制原地接管。既有来源清单按原字节保留，代码或环境变更后的新运行须使用与当前版本匹配且经审核的来源清单。

本机确认记录当前 Windows 进程用户和机器，提供操作留痕。它没有密码学身份认证、数字签名或不可抵赖性，也无法证明坐在控制台前的人员身份。负责人须控制用于确认的 Windows 会话。课程仓库仅包含实现代码。

## 离线结果分析

`tools/analyze_final_results.py` 读取本地归档 `outputs/analysis/stage7b3d/model_comparison.csv` 或同列名的汇总表。必需列为 `setting`、`seed`、`arm`、`endpoint`、`endpoint_axis`、`opportunity`、`accuracy`、`loss`、`macro_f1` 和 `worst_client_accuracy`。`arm` 取 B1 或 B2。准确率和 Macro-F1 使用 0 到 1 的比例，缺失的次级指标留空。表内每个设置与端点都应包含全部种子的两组配对。`A_iid` 和 `A_label` 需要含 `op79` 的准确率。默认采用课程报告的五个种子和 10,000 次确定性重采样。`--seeds` 可指定其他配对种子集合。

工具在新建的 `--output-dir` 中写出逐种子交互、主要统计、逐指标配对表及摘要。`--plot` 用 Matplotlib 追加主要终点和等机会准确率图。工具读取汇总表，不装载训练样本、SQLite、RNG 快照或模型检查点。归档输入和生成文件仅在本地使用。
