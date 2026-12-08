# 5、7. Tracker教师、学生及导出

## 5.1 训练前核对

Tracker在NVIDIA GPU运行Isaac物理仿真与PPO。NPU不承担这条Isaac训练链。

检查 `tracker/splits/manifest.json`，每条参考应包含完整走近、转身、到座、末尾坐稳段。训练启动日志中的实际motion数量必须等于train清单。脚本通过Hydra显式关闭官方每叶目录1,000条的上限。

**采样修复：** 当前上游场景子类先选择兼容动作与起点，随后父类再次随机选择，覆盖前一次结果。本分支将“选择参考”和“按选定参考初始化身体”分开，避免二次抽样，并增加帧0回放选项。CPU结构测试能确认调用路径，真实Isaac训练数值仍需验证。它是本次重建的修复，不宣称等同于同事未提交补丁。

## 5.2 先64环境、100次迭代

在NVIDIA节点使用 `tracker.example.json`创建local.json，核对tracker_python：

```bash
python3 repro/scripts/run.py teacher-smoke
python3 repro/scripts/run.py teacher-smoke --execute
```

通过条件：加载预期NPZ、无NaN、无OOM、训练迭代完成并保存 `model_99.pt`。只检验运行链，reward高低不作为坐稳证据。保存实际环境数、迭代时间、显存峰值。

## 5.3 双T4训练

每机一块T4时，配置为nnodes=2、nproc=1，各机node_rank=0/1，master_addr为两机可达的rank0地址。每卡1,024环境，总计2,048个并行仿真环境，梯度同步更新同一个策略。两卡在同一台机器则nnodes=1、nproc=2。

```bash
# 在两台机器分别运行各自的local.json
python3 repro/scripts/run.py teacher-train
python3 repro/scripts/run.py teacher-train --execute
```

默认5,000次迭代是本次起步预算，**不是R27精确总训练轮数**。同事在约4,200–4,700轮附近选到较好的模型，之后退化，因此应按开发集选模，不能默认最后一个权重最好。训练过程中保留reward曲线和周期checkpoint，每约500轮评估开发集，冻结选定模型后再碰测试集。

## 5.4 保存回放视频

填teacher_checkpoint为实际模型绝对路径，video_motion为dev集合里一条NPZ的绝对路径：

```bash
python3 repro/scripts/run.py teacher-video
python3 repro/scripts/run.py teacher-video --execute
```

单环境、单条参考、从帧0开始，默认600个控制步，即约12秒。视频保存在checkpoint目录 `videos/play/`。上游录像每次可能使用相同文件名，每次完成后立即复制到独立的“模型哈希/轨迹ID”目录，防止覆盖。拍视频比无渲染评估慢得多，T4可能数分钟才产出，先检查进程与日志，不因长时间无新输出就判死锁。

上游Play在失败后可能重置继续播放，视频长度也未必覆盖整条参考。**有视频不等于完整成功**，验收还需要终止原因、起始帧、参考进度及座面/脚部接触证据，见[验收协议](05-evaluation.md)。

## 7. 教师不直接等于部署学生

教师可用仿真特权状态。公开流程还需DAgger蒸馏与学生PPO微调。与坐下相关的registry示例：

```yaml
_default: labsofa
labsofa:
  checkpoint_path: /data/halo-repro/sit-v1/models/selected_teacher.pt
  filename_prefixes: [labsofa_]
  priority: 10
```

保存为数据盘上的teacher_registry.yaml，路径是真实权重。仅保留已有教师和相应数据，不能填不存在的其它技能。坐下专用学生是缩小的复现范围，不能据此声称复现论文全部运动库。

在 `tracker/`、tracker环境执行；环境数从64逐步标定，以下是运行检查预算：

```bash
python training/scripts/rsl_rl/train.py --task Halo-MotionTracking-Distillation-ProprioDepth \
  --headless --num_envs 64 --max_iterations 100 \
  --teacher_registry_yaml /data/halo-repro/sit-v1/teacher_registry.yaml \
  --motion_data_folder /data/halo-repro/sit-v1/tracker/splits/train \
  env.commands.motion.max_motions_per_subfolder=null
```

检查蒸馏动作误差和学生自身回放。通过后再按实际资源设正式迭代预算；上游参考为30,000次，但不能未经容量测量直接用4,096环境。

PostRL使用实际蒸馏权重，不能直接拿教师权重代替：

```bash
NUM_ENVS=64 python training/scripts/rsl_rl/train.py \
  --task Halo-MotionTracking-PostRL-ProprioDepth --headless --num_envs 64 --max_iterations 100 \
  --load_checkpoint_path /absolute/path/to/distilled_student.pt \
  --teacher_registry_yaml /data/halo-repro/sit-v1/teacher_registry.yaml \
  --motion_data_folder /data/halo-repro/sit-v1/tracker/splits/train \
  env.commands.motion.max_motions_per_subfolder=null
```

导出时也需真实registry及其教师权重。执行 `play.py --task Halo-MotionTracking-PostRL-ProprioDepth-Play --export_only`并传同样数据路径、registry和最终学生checkpoint。

核对ONNX输入：深度学生应为obs `[1,434]`、policy_temporal `[1,30,166]`、student_depth `[1,1,48,84]`。教师若导出obs 1021/critic_temporal/critic_height，不能塞进深度学生部署配置。只有接口和离线参考跟踪都通过后，再接Generator。
