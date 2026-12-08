# HALO 坐下任务复现工程（NPU + NVIDIA GPU）

本工程用于从官方源码重新建立数据、Generator、Tracker及仿真联调链路。Mac负责编辑与资料管理，NPU负责Kimodo和Generator，NVIDIA GPU负责Isaac物理仿真与Tracker。先复现“走近、转身、坐稳”这一项任务，再考虑扩展。

**当前交付的是工程、命令入口和验收指导，尚未在你的NPU/T4上运行训练。** 同事记录中的83/100是跟踪教师的仿真结果，不能当作本工程已取得的结果。

## 开始前先读这张表

| 内容 | 本分支状态 |
|---|---|
| 官方源码 | 基于 `35d8334e9f7dc3e2b7a7737a9a3ec34f170c809f` |
| 环境检查、命令生成、日志与数据指纹 | 已实现，CPU测试覆盖 |
| Generator按独立数据集训练 | 新入口复用官方模型和Flow Matching训练器，训练集拟合归一化参数，开发集复用 |
| NPU Generator | 原生 `torch_npu` / HCCL入口，真实硬件算子和数值验证待做 |
| NPU Kimodo | 官方自动迁移工具的实验入口，**不是同事未提交补丁的恢复版** |
| Tracker教师 | 官方PPO入口，提供小规模、双卡、视频回放命令 |
| 正式83%验收 | 缺同事完整协议和逐条产物，提供复核表与完整性检查，不伪造自动成功判据 |
| 学生蒸馏、PostRL与联调 | 指导和官方命令齐全，属于后续待执行阶段 |

## 第一次运行

在仓库根目录。若 `python3 --version`低于3.10，先用 `conda create -n halo_repro_tools python=3.11`并激活该环境，再执行下面命令：

```bash
git switch codex/halo-reproduction
# 使用Python 3.10+，先安装CPU审计和测试依赖
python3 -m venv repro/.venv
source repro/.venv/bin/activate
python -m pip install -r repro/requirements-tools.txt
python -m unittest discover -s repro/tests -v
python3 repro/scripts/doctor.py --role mac
cp repro/configs/npu.example.json repro/configs/local.json
```

修改 `local.json` 中Python环境绝对路径、数据盘目录及模型配置绝对路径。它已被Git忽略。NVIDIA机器使用 `tracker.example.json` 作为自己的 `local.json`，两种机器不共用Python环境。

```bash
# 先检查实际命令，不启动训练
python3 repro/scripts/run.py npu-probe
# 在NPU机器上显式执行
python3 repro/scripts/run.py npu-probe --execute
```

所有阶段的命令都支持预览。`--execute`将stdout/stderr写入数据盘 `runs/<时间>-<阶段>/console.log`，并保存代码提交、配置指纹、命令及退出状态。**退出码0只代表命令完成，各阶段仍需按下表检查产物。**

## Step by step路线

| 步骤 | 做什么 | 交付物与通过条件 | 说明 |
|---|---|---|---|
| 0 | 固定代码和运行环境 | 两类机器版本记录，NPU/GPU计算探针通过 | [环境准备](docs/01-environment.md) |
| 1 | NPU先生成4条候选 | 完整spec/qpos/meta，至少有过筛轨迹 | [数据产线](docs/02-data.md) |
| 2A | 给Tracker加工 | 统一座位坐标、追加坐稳段、30→50 Hz、补全刚体状态 | [数据产线](docs/02-data.md) |
| 2B | 给Generator加工 | Infinigen场景、MuJoCo/Isaac视频、parquet、stitch | [数据产线](docs/02-data.md) |
| 3 | 冻结训练/开发/测试集 | 源动作与房间隔离、SHA-256清单，测试集不参与选模 | [数据产线](docs/02-data.md) |
| 4 | NPU Generator小样本训练 | loss有限、参数更新、保存权重，开发集预测/参考视频 | [Generator](docs/03-generator.md) |
| 5 | GPU Tracker教师训练 | 64环境×100次先检查，再按显存扩到双卡 | [Tracker](docs/04-tracker.md) |
| 6 | 固定模型独立验收 | 从帧0完整回放，保存成功/脚未卸力/提前失跟证据 | [验收](docs/05-evaluation.md) |
| 7 | 蒸馏学生、PPO微调 | 学生ONNX接口核对，再做MuJoCo参考跟踪 | [Tracker](docs/04-tracker.md) |
| 8 | Generator在线接Tracker | 同初态GT/预测参考配对、完整任务结果和各层延迟 | [验收](docs/05-evaluation.md) |

步骤2A/2B及4/5可分别推进。只有双方都通过各自验收后才进入在线联调。参考生成与Generator训练会竞争NPU，首次测性能时使用独占卡。

## 这次采用的起步配置

- Kimodo：4条候选、batch 1、所有段50步，先验算子和合格轨迹。官方默认200步。不要沿用历史全段15步失败配置，也不能把50步视为保证合格。
- Generator：冻结Qwen3.5-2B，训练投影层与DiT，Flow Matching监督训练。FP32和CPU图像预处理作为NPU起点，先2 epochs。不是LoRA，也不是Tracker的PPO。
- Tracker：64个仿真环境、100次迭代验链，再做每块T4 1,024环境的容量测试。双卡共享一个策略，2,048环境不代表2,048个模型。
- 数据：训练、开发、测试都按整条轨迹划分。Generator还要隔离房间和重复渲染的源动作。少于3个独立组无法做三组隔离，应补数据。

正式规模参考约2千条Tracker训练参考、40条开发、100条测试；Generator从3/100/1,000条完整轨迹逐步扩量。它们是新实验的分档建议，历史精确清单尚未拿到。

## 与同事实验的对应

[经验、证据与缺口](docs/06-experience-and-gaps.md)列出已知失败原因、当时修复过但当前clone没有的改动，以及历史记录的证据边界。任何设备移植、采样或表示变化都要记录为新的实验配置，不能静默沿用R27名称和83%数字。

项目不自动安装驱动、不修改容器网络、不启动真机、不下载或上传私人产物。执行环境安装和数据复制命令前，请按文档核对目标机器。训练结果保存在数据盘，不提交到GitHub。
