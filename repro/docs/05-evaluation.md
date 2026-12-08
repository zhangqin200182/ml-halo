# 6、8. 验收与Generator/Tracker联调

## 6.1 三类证据分开保存

| 证据 | 能说明什么 | 不能说明什么 |
|---|---|---|
| Kimodo参考动画/房间训练视频 | 生成轨迹及视觉数据是否合理 | 训练后的Generator或Tracker效果 |
| Generator预测/参考视频 | 离线预测的方向、落点与姿态 | 身体稳定性、真实坐稳成功率 |
| Tracker物理仿真回放 | 给定参考下，策略如何执行 | Generator在线能力、学生能力、真机能力 |

每次评测保存代码提交、权重SHA-256、数据清单SHA-256、环境配置、随机种子、起始帧、终止原因、逐步轨迹和视频。不要只保留截图或汇总百分比。

## 6.2 开发集与独立测试

用dev比较训练轮次，固定选定checkpoint后才运行test。历史35/40是开发集选型，83/100是留出集最终验收，两者不能合并。

新评测应从完整参考的第0帧开始；从SIT段中间初始化后坐稳，应单列为局部跟踪，不算完整走近转身坐稳。`freeze_at_t0_prob=1`是把参考冻住，不是从帧0启动后正常跟踪。回放入口新增的 `--start_at_frame_zero`才用于后者。

冻结一个版本化协议，至少明确：

- 参考是否走到末尾、是否发生过失败重置，检查首个episode而非重置后的画面。
- “到达座面”与“完整坐稳”的区别，座面支撑、脚部卸力及持续时间的阈值与单位。
- 倾倒/关节/身体跟踪误差的终止条件，和训练/Play配置有何差异。
- WALK、TURN、SIT各阶段边界如何从参考获得。

**R27完整判据和逐条原始日志未在当前资料中找到。** 历史早期计划里的座面承重阈值不能自动当成R27正式协议。重跑前应取得同事原协议，或定义并命名新的协议，如 `sit-v1-new`，明确与历史83%不可直接同条件比较。

## 6.3 视频与复核表

至少保留三个代表案例：完整坐稳、到座但脚未卸力、提前失跟。先在dev上录，正式test中按冻结协议逐条采集。

复制 `repro/configs/tracker-review.example.csv`，每条填入：motion_file、完整motion SHA、checkpoint SHA、start_frame、status、protocol_id、reviewer、video_path和trace_path。

状态只允许：`stable_sit`、`seat_but_not_unloaded`、`early_failure`、`unverified`。无法从证据判断脚部卸力的案例填unverified，不凭视觉猜测成功。

```bash
python repro/scripts/review_tracker.py \
  --manifest /data/halo-repro/sit-v1/tracker/splits/manifest.json \
  --labels /data/halo-repro/sit-v1/eval/dev-labels.csv \
  --checkpoint /data/halo-repro/sit-v1/models/selected_teacher.pt \
  --split dev --out /data/halo-repro/sit-v1/eval/dev-review.json
```

检查器拒绝重复/遗漏轨迹、不同模型混算、非帧0回放及缺失视频/trace。结果明确标注是人工标签的完整性复核，**不会把人工标签包装成自动物理验证**。有unverified时不输出最终成功率。

## 8.1 先接参考，再接Generator

1. 在Isaac中让教师跟踪GT参考，确认能完成完整序列。
2. 用蒸馏及PostRL后的部署学生在MuJoCo跟踪同一GT参考，核对坐标、关节顺序、50 Hz与ONNX输入。
3. 对同一个初态、同一目标，分别输入GT与Generator预测参考，保存配对回放。
4. GT也失败时先定位Tracker或接口；GT成功、预测失败时分析Generator输出和参考可跟踪性。
5. 最后才做视觉闭环和长程技能编排。

预测参考也必须执行与训练参考一致的坐标变换、四元数规范化和30→50 Hz转换。不能把Generator的36维数组直接当Tracker的完整NPZ。

## 8.2 MuJoCo闭环入口

按上游 `system/README.md`构建通信和MuJoCo程序。在独立环境执行安装，复制 `system/halo_system/scripts/configs/single_task/sit_on_chair.yaml`到数据盘，替换Generator checkpoint、gen_config和学生policy_path。

```bash
python system/halo_system/scripts/run_sim.py \
  --task_config /data/halo-repro/sit-v1/sit_on_chair.yaml --web --duration 60
```

这一步运行前应先保存终端日志，官方launcher默认不保存全部节点日志。单任务关闭orchestrator先验链，多任务另需Apple Silicon/MLX的上层模型环境。当前工程没有把system线上Generator服务迁移到NPU，训练权重可先转移到官方支持的CUDA/Mac部署环境，NPU在线服务需单独适配和性能验收。

记录完整任务时间与失败位置，以及Generator整次推理、传输/排队、Tracker策略与物理控制频率。动作片段时长、策略推理频率、伺服频率不能混作一个Hz。

**阶段完成的定义：** 有可复核产物、有失败分布、有相同协议下的分母。新环境泛化、增加新技能、端到端成功、真机迁移是不同结论，分别验证。
