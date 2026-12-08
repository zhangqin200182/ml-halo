# 0. 环境与硬件准备

所有示例从仓库根目录运行。文中的 `/data/halo-repro/sit-v1` 是建议的数据盘目录，可在各节点的 `repro/configs/local.json` 修改。Mac不承担Isaac训练。

## 0.1 同一份代码，独立的Python环境

```bash
git clone https://github.com/zhangqin200182/ml-halo.git
cd ml-halo
git switch codex/halo-reproduction
git rev-parse HEAD
```

各机器使用同一提交。固定代码之后再生成数据，保存后续补丁差异。不要把Generator的CUDA安装脚本直接放到NPU环境执行，它会安装cu128版本PyTorch及CUDA扩展。

| 机器 | 环境 | 起步要求 |
|---|---|---|
| Mac | 系统Python 3.10+ | 编辑、计划、CPU数据审计、查看报告 |
| NPU | `halo_npu` | torch/torch_npu/CANN/驱动按厂商兼容表配套，至少1张可用卡 |
| NPU | `kimodo_npu` | 独立环境，Kimodo、LLM2Vec和其模型依赖，不能覆盖Generator环境 |
| NVIDIA | `tracker` | Python 3.11、Isaac Sim 5.1.0、Isaac Lab 2.3.2、torch 2.7.0 cu128 |
| NVIDIA/x86 | `halo_render`和Infinigen环境 | Blender/Infinigen生成场景，MuJoCo渲染先验链；Isaac渲染需要单独确认GPU能力 |

T4是同事实际训练资源，不是所有Isaac图形功能的通用硬件承诺。物理训练成功不等于RTX渲染可用。首次录像若失败，检查图形驱动和渲染后端，必要时使用适合渲染的NVIDIA机器。

## 0.2 NPU环境

先使用机器现有、版本匹配的Ascend容器或Python环境，不在本指南里猜测CANN/torch_npu版本。两台NPU机器必须记录并对齐驱动、CANN、torch、torch_npu、transformers版本。

```bash
npu-smi info
python -m pip show torch torch-npu torchvision
python repro/scripts/doctor.py --role npu --compute --output /data/halo-repro/sit-v1/environment/npu.json
```

探针要求NPU真实执行前向、反向，梯度与CPU参考的相对差不超过1e-3。这只验基础矩阵算子，不代表Qwen/Kimodo所有算子已通过。

Generator依赖中，transformers与官方安装脚本保持同一提交。**在已配套torch/torch_npu的环境中**补应用层依赖，不替换底层框架：

```bash
python -m pip install 'git+https://github.com/huggingface/transformers.git@c14b7b9d5523d1eeda1daeef68085d8114aa56f4'
python -m pip install numpy pyarrow pyyaml tqdm boto3 av mujoco matplotlib tensorboard
python -m pip check
```

记录安装前后 `pip freeze`。如果pip提示torch/torchvision冲突，按该机器Ascend兼容组合修正，不用 `--force` 掩盖。NPU起步不安装CUDA专用的flash-linear-attention、causal-conv1d。

Kimodo在独立NPU环境安装固定版本：

```bash
python -m pip install --no-deps 'git+https://github.com/nv-tlabs/kimodo.git@58e781898b3d7e328a676a75d3e338c45dce3ad9'
python -m pip check
```

`--no-deps`用于保护现有NPU torch栈，不表示依赖齐备。根据Kimodo固定提交的依赖清单补齐缺项，再做单条生成。aarch64编译扩展、LLM2Vec双LoRA合并等现场适配不在这个官方clone里，遇到导入/编译失败应记录错误并补适配，不能跳过。

模型需在各自环境提前下载并固定revision：Generator的 `Qwen/Qwen3.5-2B`；Kimodo的 `nvidia/Kimodo-G1-RP-v1`、两个McGill-NLP LLM2Vec仓库及 `meta-llama/Meta-Llama-3-8B-Instruct`。Llama仓库需先接受许可并使用Hugging Face现有登录凭据。不要把Token写进配置、日志或Git。

Kimodo的 `npu_entry.py`使用[Ascend官方自动迁移入口](https://www.hiascend.com/en-sg/document/detail/en/Pytorch/2620/userguide/fastexperience/docs/en/user_guide/quick_start.md)。它能映射部分PyTorch CUDA API，不能自动迁移CUDA C++、Triton扩展或保证数值等价。适配版本以[官方兼容表](https://github.com/Ascend/pytorch/blob/master/COMPATIBILITY.en.md)为准。

## 0.3 Tracker环境

在NVIDIA机器执行，安装前确认CUDA驱动与Isaac版本兼容。以下与仓库 `tracker/training/README.md`一致：

```bash
conda create -n tracker python=3.11
conda activate tracker
python -m pip install torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install 'setuptools<80' wheel
python -m pip install --no-build-isolation flatdict==4.0.1
python -m pip install 'isaacsim[all,extscache]==5.1.0' 'isaaclab[isaacsim,all]==2.3.2' --extra-index-url https://pypi.nvidia.com
python -m pip install 'rsl-rl-lib>=5.5.1,<5.6' tensorboard
python -m pip install -e tracker/training/source/halo_tracker
python repro/scripts/doctor.py --role tracker --compute --output /data/halo-repro/sit-v1/environment/tracker.json
cd tracker
python training/scripts/list_envs.py
```

Isaac启动需接受其许可。出现rsl-rl版本依赖警告时，以上游要求的5.5.1–5.6区间核对，而非任意升级。第一次训练前确认 `Halo-MotionTracking-Robot_Terrain-PreRL`任务存在。

## 0.4 容量与多机

同事T4每卡1,024环境时约11,920 MiB峰值、17.2秒/迭代；这些是旧配置记录。先64环境验链，再测256/512/1,024。不要在一张T4同时跑两个Isaac进程。场景生成、训练、录像分时安排。

NPU先单卡，再单机多卡，最后跨机。每台节点修改自己的 `node_rank`，`nnodes/nproc/master_addr/master_port`一致。当前启动器不自动建VXLAN、不改iptables。先跑独立HCCL通信检查，再做训练。旧现场VXLAN方案是环境特定经验，不应复制到新网络后直接启用。

**验收：** 代码提交一致、环境报告保存、设备探针通过、数据盘和模型缓存容量足够，随后进入4条候选的验链。
