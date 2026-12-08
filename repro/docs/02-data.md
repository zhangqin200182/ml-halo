# 1–3. 生成数据，分成Tracker与Generator两条加工路径

## 1. NPU生成4条坐下候选

复制NPU配置并填写绝对路径。配置中的 `shard` 决定全局episode ID（shard×1000+i），每片不超过1,000条。新实验使用新数据目录，不能拿旧目录的跳过逻辑冒充本次生成成功。

```bash
python3 repro/scripts/run.py motion
python3 repro/scripts/run.py motion --execute
python3 repro/scripts/run.py motion-check --execute
```

`motion`默认所有段50个去噪步。历史TURN/SIT在15步时未完成，升到50步才得到首条合格；官方当前默认200步。50是起步对照配置，不是R27精确配方。先检查转身速度、末段是否还在下落，再决定扩量。

每条输出：`episode_spec.json`（任务、物体与场景约定）、`g1_qpos.npy`（30 Hz、T×36）、`plan.npy`、`meta.json`（含 `final_gen_accepted`）。36维为骨盆xyz、四元数xyzw、29个关节角。

冻结并只把过筛轨迹交给下游：

```bash
python repro/scripts/data.py motion \
  --root /data/halo-repro/sit-v1/motion \
  --accepted /data/halo-repro/sit-v1/accepted \
  --manifest /data/halo-repro/sit-v1/manifests/motion.json
```

脚本检查完整文件、重复ID、数值有限、四元数范数、SHA-256。`final_gen_accepted`是生成时的过滤结论，还应保留独立motion-check报告与checker版本。增加分片后重新冻结到新的accepted目录，不覆盖旧清单。

## 2A. Tracker数据加工（NVIDIA节点）

将accepted与原始motion数据复制到GPU节点，保持目录结构。默认accepted是符号链接，跨机复制要用 `rsync -aL` 解引用，或冻结时使用 `--copy`。不要只复制悬空链接。

```bash
python3 repro/scripts/run.py tracker-csv --execute
python3 repro/scripts/run.py tracker-npz --execute
```

处理并不只是30→50 Hz：

1. 将原轨迹的座椅与Tracker固定沙发对齐，做统一的平面旋转和平移，移除场景地面高度。
2. 在末尾追加1秒坐稳参考，导出 `labsofa_*.csv`。
3. 插值到50 Hz，在Isaac中运动学回放，计算各刚体位置、姿态、速度，以及关节位置/速度、根状态和名称。
4. 写成Tracker训练NPZ。**渲染产生的 `traj.npz`不能直接当作这种NPZ。**

先做小规模划分；至少3条不同轨迹才能留下训练/开发/测试各1条：

```bash
python repro/scripts/data.py tracker --root /data/halo-repro/sit-v1/tracker/npz \
  --out /data/halo-repro/sit-v1/tracker/splits --dev 1 --test 1
```

正式规模使用新的实验目录和 `--dev 40 --test 100`，需要另外留出足够训练参考。脚本检查50 Hz和完整字段，拒绝重复名称/完全相同文件。`manifest.json`冻结每组文件和完整SHA-256。

## 2B. Generator数据加工（场景和渲染机器）

```bash
python3 repro/scripts/run.py scene       # 先查看安装和生成命令
python3 repro/scripts/run.py scene --execute
```

场景步骤会调用官方setup，安装Blender/Infinigen及系统依赖，必须在为此准备的Linux机器上运行。检查 `scenes/single/_done/*.json`，实际完成的场景才可供后续使用。在配置中填 `scene_dir`和 `scene_key`。

```bash
python3 repro/scripts/run.py render --execute
python3 repro/scripts/run.py stitch --execute
```

起步采用MuJoCo渲染以沿用同事路线，需EGL/ffmpeg。它与论文Isaac渲染存在视觉差异，实验记录保留 `render_backend`。切换后端或更换场景使用新的输出目录。

输出位于 `rendered/dataset/`：`data/*.parquet`、FPV/TPV视频、`episode_specs/*.json`和 `meta/`。先看1段FPV与TPV，核对机器人、座椅、转身方向及视频时间轴，再扩量。合格运动轨迹数、渲染成功数和最终训练数据数分别统计。

## 3. Generator按源动作和房间隔离

准备CSV，格式见 `repro/configs/motion-room-map.example.csv`。**source_motion_id必须填写真正的源轨迹ID**；同一动作换房间渲染后仍是同一个source_motion_id，不能换新ID掩盖重复。scene_id填写真实房间ID。

```bash
python repro/scripts/data.py generator --root /data/halo-repro/sit-v1/rendered/dataset \
  --mapping /data/halo-repro/sit-v1/motion-room-map.csv \
  --out /data/halo-repro/sit-v1/generator/splits
```

脚本把共享源动作或共享房间的数据连接成组，再按组划分，默认约60%/20%/20%的组用于训练/开发/测试。比例按组计算，轨迹数量可能不同。三个集合不会共享源动作或房间。

如果所有房间反复使用完全相同的轨迹，所有数据会连成一个大组，脚本会拒绝拆分。此时应提前预留独立轨迹和独立房间，分别生成三组数据。只换房间测到的是环境泛化，不等于新技能或新动作泛化。

各split是独立的LeRobot格式视图，包含自己的meta和相应视频/parquet引用。Generator入口只读取train/dev。测试集在选定模型后使用。小样本仅能检验数据和训练链路，不支持泛化结论。

## 扩量前必须核对

- 默认Tracker每叶目录最多读1,000条，启动器显式取消限制。训练日志的加载数量必须等于train清单。
- 生成轨迹按episode逐个核查，历史连续生成曾发生重复381条、遗漏660条。文件个数接近目标不能代替ID对账。
- Blender Cycles应明确选择GPU，避免把CPU混入渲染设备造成低利用率。场景ready队列停滞和确定性失败场景要单独记录。
- 旧台账2,000与曲线2,152不一致，本次使用冻结清单给出精确训练数。
