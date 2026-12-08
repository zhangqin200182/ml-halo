# 4. Generator在NPU上的训练与评测

## 训练目标

输入当前RGB、任务语言和前一段运动信息，输出未来150帧、约5秒的36维运动参考。冻结Qwen3.5-2B，训练视觉/语言投影与DiT动作解码器，采用Flow Matching监督训练。当前配方不使用LoRA，不与Tracker联合PPO。

`repro/scripts/train_generator.py`复用官方模型、loss和训练循环，新增NPU/HCCL入口及独立train/dev数据加载。归一化只在train上拟合。开发集按样本数汇总loss，使用FP32通信，避免上游FP64归约在NPU上的兼容问题。

## 4.1 两个epoch验链

先完成数据隔离，将 `generator_config`填为当前机器仓库下 `repro/configs/generator-npu.yaml`的绝对路径。配置使用batch 1、FP32、CPU图像预处理、15个推理去噪步。

```bash
python3 repro/scripts/run.py generator-smoke
python3 repro/scripts/run.py generator-smoke --execute
```

查看数据盘 `runs/`下的控制台日志，以及 `models/generator-smoke/`中的train.log、TensorBoard、checkpoint与reproduction.json。检查：

1. NPU内存和利用率确有变化，没有静默退到CPU运行整个模型。
2. train/dev episode ID不重叠，样本窗口数量大于0，训练参数非空。
3. loss有限，非有限梯度跳过计数为0或有明确解释。
4. 初始权重与最终权重确有变化，保存后重新加载能预测有限轨迹。
5. 保存实际运行版本和配置。不要把2 epochs称作“完成复现”。

全局名义batch = 每卡batch × rank数 × accumulation。新入口暂时只接受accumulation=1，避免上游未处理完整的epoch尾部累积造成计数混乱。DistributedSampler会补齐样本，使各rank等长；这不等同于同事R22的全局无重复无尽样本流。

## 4.2 开发集的预测与参考视频

在配置中填 `generator_checkpoint`，选择**dev目录真实存在的episode ID**填 `eval_episode`。episode 0不一定存在。

```bash
python3 repro/scripts/run.py generator-eval
python3 repro/scripts/run.py generator-eval --execute
```

这一步用NPU兼容入口加载模型，MuJoCo渲染预测和参考，输出metrics.json及视频/GIF。若当前机器不支持EGL，将权重、训练配置和dev数据复制到可渲染机器，使用官方 `generator/scripts/eval_openloop.py`在匹配设备评测。

先看转身是否完成、朝向是否突变、终点是否接近座位、是否还在下降，再解释指标：方向正确率、终点位置距离（厘米）、骨盆姿态最小旋转角（度）。方向正确不代表能坐稳，离线几何误差也不能替代物理任务成功率。

## 4.3 多卡及扩量

先在每台机器各跑一次单进程smoke，完成视频帧缓存准备。多rank同时首次生成同一缓存可能发生竞写。之后对齐数据清单和文件哈希，修改nproc、nnodes及node_rank：

```bash
python3 repro/scripts/run.py generator-train
python3 repro/scripts/run.py generator-train --execute
```

两机16卡是可选规模，先单机2卡验证再扩到8/16卡。比较单卡与多卡的3次更新，确保样本、随机数、梯度、权重和有效batch一致后，才能讨论数值等价。当前入口提供HCCL启动能力，**尚未复现同事的跨机对拍与精确断点恢复协议**。

## 4.4 训练轮数与恢复的边界

本入口按epoch训练；同事扩量实验按16,200次更新，后续生产计划按6,000次成功更新。两者不能直接互换。先在日志中记录每epoch实际optimizer更新数，再明确训练预算。

上游checkpoint保存模型和epoch，缺完整optimizer、scheduler、各rank RNG和样本游标。**本入口不提供精确续训，不能把加载权重冒充断点恢复。** 长任务前需移植同事完整恢复实现，或者补实现并验证“不中断N+1步”与“训练N步、恢复1步”一致。验证内容包括所有rank共同跳过非有限梯度、成功更新计数、LR、样本顺序和原子落盘。

第一轮先用可一次完成的小规模任务取得可解释结果，再决定增加训练量。不能因为训练loss下降就直接扩到5,000条。

## 4.5 性能记录

Generator是运动生成/扩散式模型，记录完整推理延迟，不使用TTFT/TPOT。记录设备、权重、输入图像大小、语言token数、推理步数、150帧输出长度、batch、并发情况。计时前预热，在每段计时前后调用 `torch.npu.synchronize()`，分别报告模型计算与含预处理/传输的端到端P50/P95。

同事早期P50约0.843秒、P95约0.865秒是在与生成任务共卡的条件下测得，本次不能直接视为性能目标或重测结果。独占卡先建立基线，再测并发负载。
