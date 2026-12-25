# TLIBOT TCB705 双臂 demo pipeline 记录

更新时间：2026-06-30

## 目标

当前双臂 demo 目标是做 TLIBOT TCB705 双臂叠衣服流程。硬件约定：

- 左臂 IP：`192.0.2.14`
- 右臂 IP：`192.0.2.13`
- 机械臂 SDK 控制端口：`6001`
- 遥操方式：两只 SpaceMouse 同时控制，左鼠标控制左臂，右鼠标控制右臂

从现在开始，双臂 pipeline 的新增脚本、迁移内容、启动顺序和限制都要在 README 中记录，避免后续从旧工程迁移时混淆 TCB705 / TCB710、单臂 / 双臂、SDK / ROS driver 的接口。

## 当前目录职责

本目录：

```bash
/home/ubuntu/lz/tcb_pi05_pipeline/src/tcb_pi05/double_pipeline
```

当前主要负责双臂 demo 的低层机械臂准备动作：

- 左右臂伺服上电
- 左右臂伺服下电
- 左右臂回 HOME
- 回 HOME 后打开夹爪
- 本地携带 TCB SDK Python 接口，避免依赖原始旧目录

本目录已经本地放置：

- `nrc_interface.py`
- `_nrc_host.so`

这些文件是 SDK 运行依赖。后续双臂脚本不要再通过 `sys.path` 引用旧目录里的 SDK 文件。

## 文件功能

| 文件 | 目标臂 | 功能 |
| --- | --- | --- |
| `servo_power_on_left.py` | 左臂 `192.0.2.14` | 清错、切 run mode、设置速度、伺服上电 |
| `servo_power_on_right.py` | 右臂 `192.0.2.13` | 清错、切 run mode、设置速度、伺服上电 |
| `servo_power_off_left.py` | 左臂 `192.0.2.14` | 切 teach mode、停止伺服、确认下电 |
| `servo_power_off_right.py` | 右臂 `192.0.2.13` | 切 teach mode、停止伺服、确认下电 |
| `move_home_open_gripper_left.py` | 左臂 `192.0.2.14` | 校验关节软限位，MoveJ 到 HOME，打开夹爪 |
| `move_home_open_gripper_right.py` | 右臂 `192.0.2.13` | 校验关节软限位，MoveJ 到 HOME，打开夹爪 |
| `train_pi05_lora_dual_arm.sh` | 双臂训练 | PI0.5/PI05 LoRA 训练入口，读取双臂 16D joint-target LeRobot 数据 |
| `offline_infer_check_dual_arm.py` | 双臂离线推理 | 加载 checkpoint，对双臂 LeRobot 数据做离线 action 预测检查 |
| `build_validation_eval_indices.py` | 离线验证 | 生成覆盖全部验证 episode 的 general 与 joint-limit 固定帧清单 |
| `analyze_joint_limit_gate.py` | 极限门禁 | 检查极限关节方向、保持漂移和 URDF/SDK 交集越界 |
| `analyze_joint_limit_chunk_gate.py` | chunk门禁 | 检查1/5/50步端点方向、连续命令步长和chunk内越界 |
| `analyze_rollout_report.py` | dry-run门禁 | 自动审查配置、完整步数、首步变化、关节/TCP单步、数据新鲜度及停止原因 |
| `replay_lerobot_joint_target_dual_arm.py` | 双臂真机回放 | 读取 LeRobot v3 episode action，发布双臂 joint target；支持二值或连续目标开度夹爪命令 |
| `replay_lerobot_joint_target_full_trajectory.sh` | 完整源轨迹回放 | 默认读取未切片的 403 条短裤数据，动作和录制视频可按同一倍速回放 |
| `replay_lerobot_joint_target_full_trajectory_target_opening.sh` | 完整源轨迹回放（连续夹爪） | 同上，但将数据集的夹爪 `0..1` 映射为标定目标开度 `3..1000` |
| `umi/replay_hdf5_target_opening_direct_sdk.sh` | 原始 HDF5 回放（连续夹爪） | 直接使用原始 HDF5 的 `0..1000` 夹爪开度，发布左右目标开度话题 |
| `umi/replay_hdf5_recorded_videos_range.sh` | 原始 HDF5 连续视频播放 | 指定日期目录和起止 episode，自动连续播放录制视频；不会发布动作 |
| `replay_lerobot_joint_smooth_dual_arm.py` | 平滑关节回放 | 支持原始、只三次样条、低通+三次样条；默认 80 Hz 轨迹、100 Hz 发布 |
| `replay_camera_viewer.py` | 回放窗口 | 用系统 Python 的 GUI OpenCV 显示 replay 的三路相机拼接画面 |
| `rollout_pi05_joint_target_dual_arm.py` | 双臂真机推理 | 加载 PI0.5 checkpoint，订阅当前相机/关节/夹爪状态，实时输出双臂 joint target |
| `infer_pi05_dual_arm_joint_033k_target_opening.sh` | 033k 连续夹爪推理入口 | 保留033k关节 rollout 的全部安全门禁，改用目标开度夹爪话题 |
| `train_pi05_lora_dual_arm_top140_clean_v1_relative_limit_boost.sh` | 双臂定向微调 | 从 corrected-relative 20k 起点只增强训练集极限上下文的 J4/J7 loss |
| `infer_pi05_dual_arm_top140_clean_v1.sh` | 安全dry-run入口 | 固定20k、每步重规划、关节/TCP/工作空间门禁；离线门禁未通过时阻止live |
| `infer_pi05_dual_arm_top140_clean_v1_absolute.sh` | 绝对关节目标入口 | 选择绝对关节角 checkpoint；启动前校验 `use_relative_actions=false`，否则拒绝运行 |
| `nrc_interface.py` | SDK | Python SDK 接口 |
| `_nrc_host.so` | SDK | SDK 二进制依赖 |

## 双臂叠衣服训练/离线推理/真机入口

训练、离线推理、真机回放、真机推理脚本放在本目录，不放在 `umi/` 采集目录下：

```bash
/home/ubuntu/lz/tcb_pi05_pipeline/src/tcb_pi05/double_pipeline/train_pi05_lora_dual_arm.sh
/home/ubuntu/lz/tcb_pi05_pipeline/src/tcb_pi05/double_pipeline/offline_infer_check_dual_arm.py
/home/ubuntu/lz/tcb_pi05_pipeline/src/tcb_pi05/double_pipeline/replay_lerobot_joint_target_dual_arm.py
/home/ubuntu/lz/tcb_pi05_pipeline/src/tcb_pi05/double_pipeline/replay_lerobot_joint_smooth_dual_arm.py
/home/ubuntu/lz/tcb_pi05_pipeline/src/tcb_pi05/double_pipeline/rollout_pi05_joint_target_dual_arm.py
```

默认读取的 LeRobot v3 数据集：

```text
/home/ubuntu/lz/tcb_pi05_pipeline/data/lerobot_v3/dual_arm_fold_clothes_joint_target_state16
```

默认 PI0.5 base 适配目录：

```text
/home/ubuntu/lz/tcb_pi05_pipeline/cache/huggingface/pi05_base_tcb705_dual_local
```

训练 smoke test：

```bash
cd /home/ubuntu/lz/tcb_pi05_pipeline/src/tcb_pi05/double_pipeline
MODE=smoke ./train_pi05_lora_dual_arm.sh
```

正式训练示例：

```bash
cd /home/ubuntu/lz/tcb_pi05_pipeline/src/tcb_pi05/double_pipeline
MODE=full BATCH_SIZE=2 STEPS=100000 ./train_pi05_lora_dual_arm.sh
```

离线推理检查：

```bash
cd /home/ubuntu/lz/tcb_pi05_pipeline/src/tcb_pi05/double_pipeline
/home/ubuntu/miniconda3/envs/lerobot_pi05/bin/python offline_infer_check_dual_arm.py \
  --checkpoint /home/ubuntu/lz/tcb_pi05_pipeline/outputs/lerobot/<run_name>/checkpoints/last/pretrained_model \
  --episodes 0 \
  --stride 30 \
  --max-frames 60
```

`replay_lerobot_joint_target_dual_arm.py`默认读取当前clean-v1短裤数据集，并按数据集原始30 Hz直接发布绝对`action`。`--speed`同时缩放动作与录制视频时间线（例如`--speed 2`为2倍速）。脚本自身不订阅关节状态，不做关节步长、工作区或其他限位。加`--show-cameras`后，会同时订阅全局、左腕、右腕三个ROS图像话题，在电脑上打开一个横向三画面窗口；默认每路显示区域为`640x480`，对`640x340`的全局画面上下留黑边、不拉伸；按`q`或`Esc`停止回放。当前lerobot环境的OpenCV可能是headless版，脚本会默认用系统`/usr/bin/python3`启动GUI显示子进程；可用`--camera-viewer-python`覆盖。

未切片的 403 条源数据默认入口为`replay_lerobot_joint_target_full_trajectory.sh`，其数据根目录是`data/lerobot_v3/dual_arm_fold_shorts_joint_target_state16_global_top140`。只看原始数据视频的2倍速示例：

```bash
cd /home/ubuntu/lz/tcb_pi05_pipeline/src/tcb_pi05/double_pipeline
./replay_lerobot_joint_target_full_trajectory.sh \
  --episode 0 \
  --end-episode 9 \
  --show-recorded-videos \
  --speed 2 \
  --dry-run
```

`--end-episode`是包含终点的连续视频播放范围；例如上例依次播放episode 0到9。视频dry-run默认最多显示30帧/秒，超过该速率会跳源帧，因此`--speed 10`是实际10倍速而不是被GUI解码拖慢。可通过`--max-video-fps`调整显示上限。跨episode真机回放被拒绝，避免从上一条轨迹末位直接跳到下一条初位；去掉`--dry-run`时只允许单个episode，真机默认先用`--speed 1`验证，未切片数据可能包含较大的单步关节变化。

只读取episode并生成逐帧报告、不启动ROS：

```bash
cd /home/ubuntu/lz/tcb_pi05_pipeline/src/tcb_pi05/double_pipeline
/home/ubuntu/miniconda3/envs/lerobot_pi05/bin/python replay_lerobot_joint_target_dual_arm.py \
  --episode 0 \
  --start-frame 0 \
  --max-frames 300 \
  --dry-run
```

发布双臂关节目标到当前direct-SDK replay输入：

```bash
cd /home/ubuntu/lz/tcb_pi05_pipeline/src/tcb_pi05/double_pipeline
/home/ubuntu/miniconda3/envs/lerobot_pi05/bin/python replay_lerobot_joint_target_dual_arm.py \
  --episode 0 \
  --start-frame 0 \
  --max-frames 300
```

边回放边显示三路相机：

```bash
cd /home/ubuntu/lz/tcb_pi05_pipeline/src/tcb_pi05/double_pipeline
/home/ubuntu/miniconda3/envs/lerobot_pi05/bin/python replay_lerobot_joint_target_dual_arm.py \
  --episode 0 \
  --start-frame 0 \
  --show-cameras \
  --apply-gripper
```

默认相机话题为：

```text
/global_camera/color/image_raw
/left_wrist_camera/color/image_raw
/right_wrist_camera/color/image_raw
```

夹爪默认不下发。加`--apply-gripper`后，默认会把action中的左右夹爪开度按0.5阈值转换成direct-SDK消息里的0/1夹爪信号。去掉`--max-frames`即从`--start-frame`一直回放到episode结束。

要按数据中的连续开度回放，使用新增入口；它将 `action[7]`、`action[15]` 的 `0..1` 按转换时相同的标定反变换为驱动目标开度（默认 `3=闭合`、`1000=张开`），并发布到 `/fd_robot/manipulator/receive_movetgt_left/right`。此模式会对 direct-SDK 回放消息写入夹爪 no-op，避免同时发送旧的二值命令：

```bash
cd /home/ubuntu/lz/tcb_pi05_pipeline/src/tcb_pi05/double_pipeline
./replay_lerobot_joint_target_full_trajectory_target_opening.sh \
  --episode 0 \
  --control-hz 30 \
  --apply-gripper
```

如需按实际标定缩小范围，追加 `--gripper-target-closed 50 --gripper-target-open 950`。先用 `--dry-run` 核查数据/视频；去掉 `--dry-run` 才会向夹爪发布目标。

真机 PI0.5 推理也先 dry-run，确认 checkpoint、ROS topic 和相机输入都能取到：

```bash
cd /home/ubuntu/lz/tcb_pi05_pipeline/src/tcb_pi05/double_pipeline
/home/ubuntu/miniconda3/envs/lerobot_pi05/bin/python rollout_pi05_joint_target_dual_arm.py \
  --checkpoint /home/ubuntu/lz/tcb_pi05_pipeline/outputs/lerobot/<run_name>/checkpoints/last/pretrained_model \
  --steps 30 \
  --dry-run
```

真机推理先只控制双臂，不控制夹爪：

```bash
cd /home/ubuntu/lz/tcb_pi05_pipeline/src/tcb_pi05/double_pipeline
/home/ubuntu/miniconda3/envs/lerobot_pi05/bin/python rollout_pi05_joint_target_dual_arm.py \
  --checkpoint /home/ubuntu/lz/tcb_pi05_pipeline/outputs/lerobot/<run_name>/checkpoints/last/pretrained_model \
  --steps 900
```

确认双臂动作稳定后，再打开夹爪动作：

```bash
cd /home/ubuntu/lz/tcb_pi05_pipeline/src/tcb_pi05/double_pipeline
/home/ubuntu/miniconda3/envs/lerobot_pi05/bin/python rollout_pi05_joint_target_dual_arm.py \
  --checkpoint /home/ubuntu/lz/tcb_pi05_pipeline/outputs/lerobot/<run_name>/checkpoints/last/pretrained_model \
  --steps 900 \
  --apply-gripper
```

033k joint checkpoint 的连续夹爪入口为：

```bash
cd /home/ubuntu/lz/tcb_pi05_pipeline/src/tcb_pi05/double_pipeline
APPLY_GRIPPER=true DRY_RUN=true \
  ./infer_pi05_dual_arm_joint_033k_target_opening.sh
```

该入口仍然要求 `DRY_RUN=false OFFLINE_GATE_PASSED=true` 才允许真机发布；需要目标开度时，它发布到 `/fd_robot/manipulator/receive_movetgt_left/right`，默认使用 `3=闭合、1000=张开`。

### clean-v1 corrected-relative 20k 安全入口

本次叠短裤 clean-v1 不使用上面的通用 live 示例。固定 checkpoint 的离线 opening 已明显改善，但 joint-limit 和 action chunk 门禁仍失败；当前只允许运行新入口的 dry-run：

```bash
cd /home/ubuntu/lz/tcb_pi05_pipeline
DRY_RUN=true APPLY_GRIPPER=false STEPS=100 \
  bash src/tcb_pi05/double_pipeline/infer_pi05_dual_arm_top140_clean_v1.sh
```

启动脚本会为本次运行创建独立的 `rollout_reports/<timestamp>_clean_v1_<pid>/`，并在推理结束后自动生成：

```text
run_config.json   # 本次实际参数
rollout.jsonl     # 每一步原始状态、模型action和门禁结果
analysis.json     # 机器可读严格判定
analysis.md       # 人工复核摘要
```

也可以对指定报告重新分析：

```bash
/usr/bin/python3 src/tcb_pi05/double_pipeline/analyze_rollout_report.py \
  src/tcb_pi05/double_pipeline/rollout_reports/<本次目录>
```

新入口固定：

- corrected-relative 20k checkpoint，不使用失败的25k极限定向分支。
- `REPLAN_STEPS=1`，每步重新观察和推理；禁止执行当前离线失败的5步开放环chunk。
- 初始5 Hz、1度最大关节单步、10 mm最大TCP单步。普通关节单步超限时整组14维关节delta同比例缩放到1度，保留方向和相对比例；不是丢弃整条动作。
- 目标必须位于URDF与direct-SDK关节限位交集内；越界拒绝并停止，不发送clamp后的目标。
- 保留当前保守的TCP x/z工作空间阈值。
- 打印首action关节变化和门禁结果。live时还要求终端输入`PUBLISH`。
- 报告首步左右TCP有符号XYZ变化；左臂首步负X后退超过5 mm时，dry-run自动判FAIL。
- 把模型决策耗时计入状态/图像年龄；5 Hz下单次决策超过200 ms会记录deadline miss并判FAIL。
- 正式计步前执行1次不发布动作的CUDA warm-up；报告分别保留raw action和guarded action，不能只看缩放后的结果。
- clean-v1沿用原有`/tlibot_vr_direct_sdk/current_joint_states`关节观测话题。
- direct-SDK joint消息使用gripper字段`-1`表示no-op；`APPLY_GRIPPER=false`时后端不再误发打开夹爪命令，原有`0/1`开合语义保持不变。

当前`OFFLINE_GATE_PASSED=false`。把`DRY_RUN`改为false会在加载模型和ROS前直接退出；完成在线100步dry-run审查和现场硬件检查前，不得覆盖该门禁。

### clean-v1 absolute-action 推理入口

如果要测试之前用绝对关节角训练的版本，使用独立入口，不要把相对/ delta checkpoint 传给它：

```bash
cd /home/ubuntu/lz/tcb_pi05_pipeline
DRY_RUN=true APPLY_GRIPPER=false STEPS=100 \
  bash src/tcb_pi05/double_pipeline/infer_pi05_dual_arm_top140_clean_v1_absolute.sh
```

该入口默认使用绝对关节角训练 run 的 `100000` checkpoint：

```text
outputs/lerobot/pi05_tcb705_dual_fold_shorts_clean_v1_absolute_20k_20260718_141553/checkpoints/100000/pretrained_model
```

可用 `CHECKPOINT=/home/ubuntu/lz/tcb_pi05_pipeline/outputs/lerobot/pi05_tcb705_dual_fold_shorts_clean_v1_absolute_20k_20260718_141553/checkpoints/020000/pretrained_model` 覆盖为 20k。入口会读取 checkpoint 配置并强制确认 `use_relative_actions=false`；推理后处理直接得到绝对 joint target，不再把模型输出加到当前 state 上。该绝对版本的 opening 离线门禁此前仍未通过，live 前必须由操作者确认风险并显式设置 `OFFLINE_GATE_PASSED=true`。

`analysis.json` 中的 `gate=PASS` 只表示这次在线观测条件下的 dry-run 未触发安全拒绝，不等于完整任务一定成功。

live模式不调用dry-run分析器；仍保存`run_config.json`和逐步`rollout.jsonl`。模型没有任务完成终止头，完整任务必须由操作者在完成时按`Ctrl+C`正常结束。

dry-run不会发布动作，因此机器人关节状态在100步内通常保持不变；这轮检查是在真实相机输入和真实起始关节状态下重复采样模型输出与安全过滤结果，不是闭环任务执行验证。

真机回放和clean-v1真机推理都通过下面两个direct-SDK话题输出双臂绝对关节目标，消息类型为`std_msgs/msg/Float64MultiArray`：

```text
/left/rollout/joint_position_absolute_raw
/right/rollout/joint_position_absolute_raw
```

运行时必须以`DIRECT_ENABLE_REPLAY_INPUTS=1`启动`start_tlibot_tcb705_dual_vr_direct_sdk.sh`。若要完全按数据原始相邻帧目标回放，将后端`DIRECT_ABSOLUTE_JOINT_MAX_STEP_DEG=0`；该设置只关闭后端的单步比例缩放，SDK代码中的硬关节范围检查仍保留。`DIRECT_REPLAY_INPUT_ONLY=1`用于避免VR输入与replay输入同时控制机械臂。

## 当前 HOME 位姿

左右臂当前 HOME 目标一致，单位是度：

```text
[0, -30, 0, 0, 0, -30, 0]
```

`move_home_open_gripper_*.py` 会在下发前读取每个关节软件限位，确认 HOME 不越界；到位判断阈值为 `0.5 deg`，超时时间为 `120 s`。

## 运行环境

SDK 脚本会自动查找下面的 Python 3.10 动态库路径，并在需要时重启当前 Python 进程：

```bash
/home/ubuntu/miniconda3/envs/tcb705/lib
/home/ubuntu/miniconda3/pkgs/python-3.10.20-h3c07f61_0_cpython/lib
```

夹爪动作依赖 ROS2 Jazzy、单夹爪 underlay 里的 `fd_msgs/serial`，以及双夹爪 overlay：

```bash
/opt/ros/jazzy/setup.bash
/home/ubuntu/lz/gripper/gripper_single/install/setup.bash
/home/ubuntu/lz/gripper/gripper_fh/fd_manipulator_cpp_pkg_double_hands/install/setup.bash
```

双夹爪启动入口：

```bash
cd /home/ubuntu/lz/gripper/gripper_fh/fd_manipulator_cpp_pkg_double_hands
./start_dual_grippers.sh
```

默认串口：

- 左夹爪：`/dev/ttyUSB1`
- 右夹爪：`/dev/ttyUSB0`
- 左右夹爪当前串口协议 ID：`1`。实测改为 `0` 后两侧均不响应，因此这里保持驱动原可用值。

如果实际枚举不同，启动时覆盖：

```bash
LEFT_GRIPPER_DEV=/dev/ttyUSB0 RIGHT_GRIPPER_DEV=/dev/ttyUSB1 ./start_dual_grippers.sh
```

当前双夹爪服务：

```bash
/fd_robot/manipulator/left_Setmovemax
/fd_robot/manipulator/right_Setmovemax
fd_msgs/srv/Setmovemax
```

当前 3D 鼠标夹爪命令话题：

```bash
/fd_robot/fd_gripper_left
/fd_robot/fd_gripper_right
```

`0` 表示打开，`1` 表示闭合并持续给力。左右回 HOME 脚本已经分别调用 `left_Setmovemax` / `right_Setmovemax` 打开夹爪。

## 基础启动顺序

进入目录：

```bash
cd /home/ubuntu/lz/tcb_pi05_pipeline/src/tcb_pi05/double_pipeline
```

确认机器人周围安全后，分别给左右臂上电：

```bash
python3 servo_power_on_left.py
python3 servo_power_on_right.py
```

如需跳过交互确认：

```bash
python3 servo_power_on_left.py --yes
python3 servo_power_on_right.py --yes
```

另开终端启动双夹爪驱动：

```bash
cd /home/ubuntu/lz/gripper/gripper_fh/fd_manipulator_cpp_pkg_double_hands
./start_dual_grippers.sh
```

回 HOME 并打开夹爪：

```bash
python3 move_home_open_gripper_left.py
python3 move_home_open_gripper_right.py
```

只回 HOME，不打开夹爪：

```bash
python3 move_home_open_gripper_left.py --skip-gripper
python3 move_home_open_gripper_right.py --skip-gripper
```

结束后下电：

```bash
python3 servo_power_off_left.py
python3 servo_power_off_right.py
```

## 双 3D 鼠标遥操记录

遥操工程当前放在：

```bash
/home/ubuntu/lz/spacemouse_ros2
```

详细说明：

```bash
/home/ubuntu/lz/spacemouse_ros2/DUAL_TELEOP_README.md
```

当前使用 3D 鼠标的定位：先跑通双臂采集链路，不把 3D 鼠标作为最终遥操形态。VR 遥操已经在当前链路中跑通，3D 鼠标入口继续保留作为回退和对照。VR 替换原则是输入层替换，后端接口保持一致：

- 左臂笛卡尔 delta：`/left/rollout/cartesian_delta_action_raw`
- 右臂笛卡尔 delta：`/right/rollout/cartesian_delta_action_raw`
- 或者直接输出等价的 `/teleop/joint_targets_left`、`/teleop/joint_targets_right`

因此当前阶段要优先稳定采集链路、话题命名、双臂 IK、driver relay 和数据格式。输入设备层先用 SpaceMouse 验证闭环，后续 VR 只替换最前端输入映射层，尽量不改后面的 IK、driver、采集和训练数据接口。

当前遥操链路：

```text
left SpaceMouse  -> /left/spacemouse/raw  -> /left/rollout/cartesian_delta_action_raw
right SpaceMouse -> /right/spacemouse/raw -> /right/rollout/cartesian_delta_action_raw
                                      -> dual IK
                                      -> /teleop/joint_targets_left
                                      -> /teleop/joint_targets_right
                                      -> relay 合成 14 关节
                                      -> /tl_driver/joint_trajectory
```

遥操脚本入口：

```bash
cd /home/ubuntu/lz/spacemouse_ros2
./start_tlibot_tcb705_dual_spacemouse.sh
```

VR 遥操脚本入口：

```bash
cd /home/ubuntu/lz/spacemouse_ros2
./start_tlibot_tcb705_dual_vr.sh
```

VR 当前链路：

```text
XRoboToolkit controllers
  -> Python 3.10 SDK 读取手柄 pose
  -> localhost UDP delta bridge
  -> Python 3.12 ROS2 bridge
  -> /left/rollout/cartesian_delta_action_raw
  -> /right/rollout/cartesian_delta_action_raw
  -> dual IK
  -> /teleop/joint_targets_left
  -> /teleop/joint_targets_right
  -> relay 合成 14 关节
  -> /tl_driver/joint_trajectory
```

VR 拆成 SDK 进程和 ROS2 bridge 进程，是因为 XRoboToolkit SDK 当前是 Python 3.10 扩展，而 ROS Jazzy `rclpy` 是 Python 3.12 扩展，不能放在同一个 Python 进程里。

VR 默认控制方式：

- 左/右手柄 `grip`：按住才驱动对应机械臂运动，松开后停止并重置 VR 参考帧。
- 左/右手柄 `trigger`：控制对应夹爪开合信号。
- 左手柄 `X`：左臂复位。
- 右手柄 `A`：右臂复位。

VR 当前按采集主频对齐，默认 30Hz：

```text
VR_PUBLISH_HZ=30.0
DUAL_IK_PUBLISH_HZ=30.0
VR_DRIVER_TRAJECTORY_HZ=30.0
```

这个设置用于和 30Hz 相机、夹爪、机械臂数据按最低稳定频率对齐。机械臂底层可以更高频，但采集 action/topic 主频不需要高于相机太多。

VR delta 当前已按 3D 鼠标手感重新缩放，避免 tracking pose 微分过大导致机械臂卡顿：

```text
VR_TRANSLATION_SCALE=0.5
VR_ROTATION_SCALE=1.0
VR_MAX_DELTA_MM=1.0
VR_MAX_DELTA_RPY_RAD=0.003
VR_DELTA_DEADZONE_MM=0.05
VR_DELTA_RPY_DEADZONE_RAD=0.0005
VR_DELTA_SMOOTHING_ALPHA=0.35
```

如果需要临时调快，可以从平移尺度开始小幅增加，不优先改频率：

```bash
VR_TRANSLATION_SCALE=0.8 VR_MAX_DELTA_MM=1.5 ./start_tlibot_tcb705_dual_vr.sh
```

默认 HID 绑定：

- `SPACEMOUSE_HID_INDEX_LEFT=0`
- `SPACEMOUSE_HID_INDEX_RIGHT=1`

左右鼠标反了时：

```bash
SPACEMOUSE_HID_INDEX_LEFT=1 SPACEMOUSE_HID_INDEX_RIGHT=0 \
  ./start_tlibot_tcb705_dual_spacemouse.sh
```

遥操依赖外部 TLIBOT 双臂 driver，driver 需要满足：

- 发布 `/tl_driver/current_joint_states`
- 订阅 `/tl_driver/joint_trajectory`

本机找到的参考 driver 源码：

```bash
/home/ubuntu/tl_pkg/src/test/home/user/fd_ws/src/standard/fd_arm/tcb_ros2_ws
```

按当前项目规则，原目录只读参考；已经复制到 lz 下进行后续适配：

```bash
/home/ubuntu/lz/tlibot_tcb705_driver_ws
```

该 driver 的双臂参数约定：

- `arm_mode:=dual`
- `ip1:=192.0.2.14`，左臂
- `ip2:=192.0.2.13`，右臂
- 当前推荐 SDK：`sdk_version1:=2403`、`sdk_version2:=2403`
- `dof1:=7`
- `dof2:=7`
- `arm_control_mode1:=servo_j`
- `arm_control_mode2:=servo_j`

当前 lz 复制件里已统一的配置：

- `/home/ubuntu/lz/tlibot_tcb705_driver_ws/src/tl_driver/config/tl_driver_config.yaml`
- `/home/ubuntu/lz/tlibot_tcb705_driver_ws/src/tl_driver/tl_driver/tl_driver.py`

这两个位置的默认 IP 均为左臂 `192.0.2.14`、右臂 `192.0.2.13`。如果以后不用 `start_tcb705_dual_driver.sh`，而是直接 launch `tl_driver.launch.py`，也不会回到旧的 `192.168.2.x`。

URDF 也必须和控制器直角坐标保持一致。实机校验发现控制器 `currentpos_inquiry(1)` 对应官方 default TCB705 链路加 TCP 末端帧，而不是 straight/link7。当前 lz 下 TCB705 模型已统一为：

- SDK 配置：`ARM_TYPE: TCB705_05`、`ORIGIN_TYPE: default`
- 关节链尺寸来源：`/home/ubuntu/lz/tl_robot_ros2_ascii/src/tl_description/urdf/tl_tcb705.urdf`
- 末端控制帧：`tl_robot_link_end` / `left_tl_robot_link_end` / `right_tl_robot_link_end`
- TCP 固定变换：从 link7 平移约 `[-0.447, 0.199, 57.675] mm`，绕 Z 旋转约 `-pi`

用实机样本验证后，单臂和双臂 URDF 的 FK 对控制器 cart 误差约 `0.0003 mm`、旋转误差小于 `0.005 deg`。

当前 driver 调试结论：

- `2207` 协议可以连接左右臂的 `6001/7000`，但 `currentpos_inquiry()` 没有返回 `position`；日志表现为 `状态读取缺少 position: pos=None`。此时速度、扭矩 key 能返回，但 `/tl_driver/current_joint_states` 仍不能正常发布。
- `2403` 协议已经能连接左右臂，并完成 `RobotArmFunction` / TCB705 FK 初始化；日志中出现 `TLDriver initialized, arm_mode=dual`。当前优先用 `2403` 继续验证关节状态 topic。

当前推荐启动命令：

```bash
cd /home/ubuntu/lz/tlibot_tcb705_driver_ws

TLIBOT_SDK_VERSION_LEFT=2403 TLIBOT_SDK_VERSION_RIGHT=2403 \
  ./start_tcb705_dual_driver.sh
```

启动后不要直接接 3D 鼠标，先另开终端确认 driver 状态输出：

```bash
source /opt/ros/jazzy/setup.bash
source /home/ubuntu/lz/tlibot_tcb705_driver_ws/install/setup.bash

ros2 topic echo /tl_driver/current_joint_states --once
ros2 topic info /tl_driver/joint_trajectory
```

只有 `/tl_driver/current_joint_states` 能看到左右 14 个关节的 `name` 和 `position` 后，才继续。当前 `tl_driver` 的 `servo_j` 模式还需要显式打开 driver 内部的 `servo_j` 控制通道：

```bash
ros2 topic pub --once /tl_driver/cmd std_msgs/msg/String "{data: arm_power_on}"
```

看到 driver 终端输出双臂上电完成后，才进入 3D 鼠标遥操验证。结束遥操前后如需让 driver 停止 servo_j，可发送：

```bash
ros2 topic pub --once /tl_driver/cmd std_msgs/msg/String "{data: arm_power_off}"
```

注意：不要用 `ros2 run tl_driver tl_driver_node` 启动当前复制件。该入口脚本 shebang 固定为 `/usr/bin/python3`，系统 Python 没有 `pinocchio`，会报 `ModuleNotFoundError: No module named 'pinocchio'`。当前启动方式改为使用 lz 复制件里的脚本，它会先激活 `tl_lerobot`，再 source ROS 和 driver install：

```bash
cd /home/ubuntu/lz/tlibot_tcb705_driver_ws
./start_tcb705_dual_driver.sh
```

## 三相机采集入口

当前双臂采集相机配置：

- 左腕部：D405
- 右腕部：D405
- 全局视角：D455

三相机固定 serial 直连发布脚本：

```bash
/home/ubuntu/lz/tcb_pi05_pipeline/src/tcb_pi05/double_pipeline/direct_three_camera_topics.py
```

先确认当前 RealSense serial：

```bash
cd /home/ubuntu/lz/tcb_pi05_pipeline/src/tcb_pi05/double_pipeline
python3 direct_three_camera_topics.py --list-devices
```

启动三相机 topic：

```bash
cd /home/ubuntu/lz/tcb_pi05_pipeline/src/tcb_pi05/double_pipeline
python3 direct_three_camera_topics.py \
  --global-serial <D455_SERIAL> \
  --left-wrist-serial <LEFT_D405_SERIAL> \
  --right-wrist-serial <RIGHT_D405_SERIAL>
```

也可以用环境变量固定 serial：

```bash
GLOBAL_D455_SERIAL=<D455_SERIAL> \
LEFT_D405_SERIAL=<LEFT_D405_SERIAL> \
RIGHT_D405_SERIAL=<RIGHT_D405_SERIAL> \
python3 direct_three_camera_topics.py
```

默认发布话题：

```text
/global_camera/color/image_raw
/left_wrist_camera/color/image_raw
/right_wrist_camera/color/image_raw
```

采集配置模板：

```bash
/home/ubuntu/lz/tcb_pi05_pipeline/src/tcb_pi05/double_pipeline/capture_config.yaml
```

该模板包含：

- `/tl_driver/current_joint_states`
- `/fd_robot/arm_pose_single_left`
- `/fd_robot/arm_pose_single_right`
- `/fd_robot/manipulator/current_opening_left`
- `/fd_robot/manipulator/current_opening_right`
- `/global_camera/color/image_raw`
- `/left_wrist_camera/color/image_raw`
- `/right_wrist_camera/color/image_raw`

双臂三相机采集脚本已经本地化到 `double_pipeline`，不要从 `pipeline/datatools` 调用旧脚本。当前本地副本包括：

```text
capture_data.py
data_sync.py
clean_file_new.py
data_process.py
data_to_hdf5_teleop.py
TL_record_double.sh
```

一键采集入口：

```bash
cd /home/ubuntu/lz/tcb_pi05_pipeline/src/tcb_pi05/double_pipeline
./TL_record_double.sh
```

该入口只调用当前 `double_pipeline` 目录内的本地副本；核心采集、同步、清理、HDF5 打包逻辑保持原 datatools 逻辑，默认接收话题和目录名切换为双臂三相机：

```text
camera/color/global_camera
camera/color/left_wrist_camera
camera/color/right_wrist_camera
arm/jointState/dualArmJoint
arm/endPose/l
arm/endPose/r
gripper/encoder/l
gripper/encoder/r
```

验证模式下只采原始文件，不清理、不打 HDF5：

```bash
DATATOOLS_SKIP_CLEAN=1 ./TL_record_double.sh
```

双臂 VR 三相机采集推荐启动顺序：

1. 启动 TLIBOT 双臂 driver，并确认 `/tl_driver/current_joint_states` 有 14 个关节。
2. 启动双夹爪 driver，默认左 `/dev/ttyUSB1`、右 `/dev/ttyUSB0`。
3. 启动三相机 topic，确认三路 image topic 都有 30Hz 左右。
4. 启动 VR 遥操，默认 30Hz，确认机械臂和夹爪能动。
5. 启动 `TL_record_double.sh` 采集。

关键检查命令：

```bash
ros2 topic hz /tl_driver/current_joint_states
ros2 topic hz /fd_robot/manipulator/current_opening_left
ros2 topic hz /fd_robot/manipulator/current_opening_right
ros2 topic hz /global_camera/color/image_raw
ros2 topic hz /left_wrist_camera/color/image_raw
ros2 topic hz /right_wrist_camera/color/image_raw
```

采集输出目录默认仍在：

```bash
/home/ubuntu/lz/tcb_pi05_pipeline/data/hdf5_data
```

如需改输出根目录：

```bash
DOUBLE_DATATOOLS_DATA_PATH=/home/ubuntu/lz/tcb_pi05_pipeline/data/hdf5_data_test ./TL_record_double.sh
```

## 当前已完成的遥操适配

- 复制并整理 `/home/ubuntu/tl_xh/spacemouse_ros2` 到 `/home/ubuntu/lz/spacemouse_ros2`
- 同步支持多 HID 设备的 `spacemouse_ros2` 节点
- 同步 TCB705 双臂 URDF：`tl_robot_description/urdf/dual_tcb705.urdf`
- 双臂 IK 默认改为使用 `dual_tcb705.urdf`
- 启动脚本固定为 TLIBOT TCB705 双臂 IP：左 `192.0.2.14`，右 `192.0.2.13`
- 增加 `tl_teleop_targets_to_driver_trajectory.py`，把左右 IK 目标合成完整 14 关节 `JointTrajectory`
- 修正 conda/ROS 环境顺序：先 `conda activate tl_lerobot`，再 source ROS，使 `rclpy`、`scipy`、`pinocchio` 能同时导入
- 构建通过：`spacemouse_ros2`、`tl_robot_description`
- 明确当前 3D 鼠标只是采集链路验证输入，后续可由 VR 输入替代
- 复制 TLIBOT driver 到 `/home/ubuntu/lz/tlibot_tcb705_driver_ws`，只构建 `tl_driver`
- 在复制件的 SDK 中增加 `sdk._colorlog_compat`，系统 Python 没有 `colorlog` 时自动退回普通日志格式
- 增加 `/home/ubuntu/lz/tlibot_tcb705_driver_ws/start_tcb705_dual_driver.sh`，用 `tl_lerobot` 环境启动 driver，避免系统 Python 缺 `pinocchio`
- 在复制件的 SDK 中增加控制周期查询 fallback：`control_cycle_inquire()` 返回 `None` 时使用默认 `10 ms`，避免 driver 初始化直接崩溃
- 将复制件 SDK 配置改为 `ARM_TYPE: TCB705_05`、`ORIGIN_TYPE: default`，避免继续使用 TCB710 或错误 straight 运动学配置
- 将复制件 driver 默认 IP 统一为左 `192.0.2.14`、右 `192.0.2.13`，避免直接 launch 时使用旧 `192.168.2.x`
- 将 lz 下 TCB705 URDF 统一为控制器 cart 对齐的 default + TCP `link_end` 形态，避免 SpaceMouse IK、SDK FK、description 模型使用不同关节定义
- 在复制件 SDK 的 `currentpos_inquiry()` 中增加 `position is None` 保护，让 driver 能输出更明确的状态查询诊断日志
- 实机调试确认：`2207` 连接成功但当前位置不返回；`2403` 能完成左右臂 driver 初始化，下一步验证 `/tl_driver/current_joint_states`
- 增加本地双臂三相机采集入口 `TL_record_double.sh`，运行时不调用旧 `pipeline/datatools` 目录；只复用其核心逻辑的本地副本并切换默认话题/目录名。

## 当前限制和待确认

- `double_pipeline` 的准备脚本使用 SDK 直连 `6001`，遥操链路使用 ROS `tl_driver`，两者属于不同控制入口；实际 demo 时不要同时让 SDK 运动脚本和 ROS driver 抢控制同一机械臂。
- `/home/ubuntu/lz/spacemouse_ros2` 里仍有一些旧 TCB710 相关文件和历史备份；当前双臂 TCB705 遥操只以 `DUAL_TELEOP_README.md` 和 `start_tlibot_tcb705_dual_spacemouse.sh` 为准。
- TLIBOT driver workspace 当前需要单独编译并启动，不由 SpaceMouse 脚本自动启动。
- VR 遥操已经跑通，但采集数据仍应标注输入设备来源和当次 VR scale/deadzone/filter 参数。

## 后续迁移记录规则

以后迁移到双臂 pipeline 的内容，至少记录：

1. 新增或修改的文件路径。
2. 文件负责的阶段：准备、驱动、遥操、采集、同步、转换、训练、推理、评估、日志。
3. 机器人型号、IP、ROS 话题、service、数据路径。
4. 入口命令和推荐启动顺序。
5. 当前是否实机验证，未验证的限制必须写清楚。
6. 如果从旧 TCB710 或单臂工程迁移，必须写明哪些接口已经改成 TCB705 双臂，哪些还没有改。
7. 操作只能在/home/ubuntu/lz下进行，不允许改这之外的内容，需要用到其他文件内容，需要复制到/home/ubuntu/lz下进行适配
