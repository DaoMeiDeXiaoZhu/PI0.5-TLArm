# UMI

## 数据发布程序说明

数据发布模式包含3种模式：UMI、pika遥操以及3D鼠标遥操710

对应了三个启动脚本start.sh、tele_start.sh、start_3Dmouse.sh

希望启动对应的数据发布脚本，需要首先安装对应模式的程序以及环境，后续将打包成docker镜像，将镜像下载下来后即可启用

遥操作还需要配置控制对应机械臂的脚本以及环境

**值得说明的是，为了让捕获的数据可以对齐，数据发布各话题时，需要在Header中保存时间戳**

## 数据保存脚本说明

由于UMI、pika遥操数据采集均须要经过pika本身的库，因此二者分别对应了单独的数据保存脚本：record.sh以及record_teleop.sh。3D鼠标遥操710以及W2机器人数据采集则可以统一使用TL_record.sh进行数据保存，其基础功能与record.sh保持一致，额外增加了参数设置当前采集的机械臂数量，以及模式。如果有需要可以修改对应模式下的yaml文件以更改其捕获的话题以及保存的位置。

完成保存数据后将会把采集到的末端位置轨迹进行回放并进行跳变检测

## datatools说明

capture_data.py脚本用于TL_record.sh脚本的数据捕获功能

data_sync.py脚本用于将各传感器数据进行同步并生成对应的sync文件

data_process.py用于将视频流转化为base64格式以及统计如视频帧率、标准差等统计量并保存到stats.json文件中

data_to_hdf5_*脚本对应各中模式的数据转换，将原始数据保存到hdf5的落盘数据格式

datatool_hdf5.py脚本包含了检查视频流、当前数据结构以及对应数据有效性检查的函数并提供使用示例代码

interactive_migrate.py脚本可以依次显示目标路径下的各episode下数据的轨迹以及跳变情况，按下p则会将该episode下数据转移到新路经下并重新命名当前episode次序，当异常明显时则可以按下m跳过这一条数据

## TCB705 双臂 VR 采集入口

更新时间：2026-07-16

当前 TCB705 双臂采集保留 VR 和同构臂两套入口，最终 HDF5 / LeRobot 数据合同一致。

VR direct-SDK 原流程不变，仍使用：

```bash
start.sh
TL_record.sh
datatools/capture_config_VR.yaml
datatools/data_to_hdf5_double.py
```

`start.sh` 负责发布 RealSense 彩色图像话题，`TL_record.sh` 负责采集、同步、清理和 HDF5 打包。采集使用 VR direct-SDK 遥操链路的实机状态话题，不使用 `tl_driver`。

当前采集 topic 合同：

```text
/tlibot_vr_direct_sdk/current_joint_states         -> arm/jointState/directSdkJoint
/tlibot_vr_direct_sdk/arm_pose_left                -> arm/endPose/l
/tlibot_vr_direct_sdk/arm_pose_right               -> arm/endPose/r
/fd_robot/manipulator/left_current_opening_left    -> gripper/encoder/l
/fd_robot/manipulator/right_current_opening_right   -> gripper/encoder/r
/global_camera/color/image_raw                     -> camera/color/global_camera
/left_wrist_camera/color/image_raw                 -> camera/color/left_wrist_camera
/right_wrist_camera/color/image_raw                -> camera/color/right_wrist_camera
```

`data_to_hdf5_double.py` 打包后的 `joint` 为 16 维：

```text
left_j1..left_j7, left_gripper, right_j1..right_j7, right_gripper
```

末端位姿 `eef_pose` 为 14 维：

```text
left_xyz_rpy, left_gripper, right_xyz_rpy, right_gripper
```

其中 `/tlibot_vr_direct_sdk/arm_pose_left` 和 `/tlibot_vr_direct_sdk/arm_pose_right`
由 direct-SDK 节点根据当前关节角、`dual_tcb705.urdf` 和参考 `RobotKinematics`
正运动学计算得到。原始 `Float64MultiArray` 顺序是：

```text
[x, y, z, qx, qy, qz, qw]
```

`datatools/capture_data.py` 会把该四元数转成 `roll/pitch/yaw` 后，再由
`data_to_hdf5_double.py` 打包为 `eef_pose`。

## 同构臂采集入口

同构臂路线走 `tl_driver`，不要和 VR direct-SDK 同时运行。控制入口：

```bash
cd /home/ubuntu/lz/spacemouse_ros2
./start_tlibot_tcb705_dual_isomorphic_driver.sh
```

该脚本会复用已有 `/tl_driver/current_joint_states`；如果没有检测到 driver，
默认后台启动：

```bash
/home/ubuntu/lz/tlibot_tcb705_driver_ws/start_tcb705_dual_driver.sh
```

同构主手串口默认：

```text
ISOMORPHIC_LEFT_PORT=/dev/ttyUSB0
ISOMORPHIC_RIGHT_PORT=/dev/ttyUSB1
```

如果同构主手和夹爪串口冲突，启动前改环境变量，例如：

```bash
ISOMORPHIC_LEFT_PORT=/dev/ttyACM0 \
ISOMORPHIC_RIGHT_PORT=/dev/ttyACM1 \
./start_tlibot_tcb705_dual_isomorphic_driver.sh
```

新增脚本只改变运行入口，不改变 `tcb_isomorphic_teleop` 的主从关节映射逻辑：

```text
同构主手 -> /teleop/joint_targets_left|right
          -> /tl_driver/joint_trajectory
          -> 真实从臂
```

同构臂复位按钮也接到当前 TCB705 HOME 轨迹，和 VR reset 使用同一组目标：

```text
/tl_control/reset_cmd_l -> reset_pose_left.json  -> /tl_driver/joint_trajectory
/tl_control/reset_cmd_r -> reset_pose_right.json -> /tl_driver/joint_trajectory

left HOME  = [0, 0, 0, 0, 0, -15, -90] deg
right HOME = [0, 0, 0, 0, 0, -15,  90] deg
```

同构臂原包短按发布 `2`、长按发布 `1`；这里两者都按“回 HOME”处理。

为了让采集数据格式和 VR 路线一致，脚本还会启动：

```text
/tl_driver/current_joint_states
  -> 直接由 capture_config_isomorphic.yaml 采集为 arm/jointState/directSdkJoint

/tl_driver/current_joint_states + dual_tcb705.urdf 正运动学
  -> /isomorphic_capture/arm_pose_left
  -> /isomorphic_capture/arm_pose_right
```

同构臂采集入口：

```bash
cd /home/ubuntu/lz/tcb_pi05_pipeline/src/tcb_pi05/double_pipeline/umi
./TL_record_isomorphic.sh double
```

它使用：

```bash
datatools/capture_config_isomorphic.yaml
```

但保存路径仍保持：

```text
arm/jointState/directSdkJoint
arm/endPose/l
arm/endPose/r
gripper/encoder/l
gripper/encoder/r
```

因此 `data_to_hdf5_double.py` 仍会输出同样的：

```text
joint    = left_j1..left_j7, left_gripper, right_j1..right_j7, right_gripper
eef_pose = left_xyz_rpy, left_gripper, right_xyz_rpy, right_gripper
```

## HDF5 direct-SDK 回放

当前真机回放脚本支持两种模式：

```text
--mode joint  读取 HDF5 joint，直接回放关节角，不走 IK
--mode eef    读取 HDF5 eef_pose，回放绝对末端位姿，走 direct-SDK 节点里的 IK
```

默认 `--mode joint` 会把左右臂 7 个关节角直接发布到：

```text
/left/rollout/joint_position_absolute_raw
/right/rollout/joint_position_absolute_raw
```

消息格式为 `std_msgs/Float64MultiArray`：

```text
[j1_rad, j2_rad, j3_rad, j4_rad, j5_rad, j6_rad, j7_rad, gripper_signal, active]
```

`--mode eef` 会发布到：

```text
/left/rollout/eef_pose_absolute_raw
/right/rollout/eef_pose_absolute_raw
```

消息格式为 `std_msgs/Float64MultiArray`：

```text
[x, y, z, roll, pitch, yaw, gripper_signal, active]
```

direct-SDK 节点收到 joint 模式消息后直接转成角度并用 `servoJ` 执行；收到 eef 模式消息后会用 IK 求关节角再执行。先 dry-run 检查轨迹长度和单步跳变，不会动机器人：

```bash
cd /home/ubuntu/lz/tcb_pi05_pipeline/src/tcb_pi05/double_pipeline/umi
/home/ubuntu/miniconda3/envs/tl_lerobot/bin/python replay_hdf5_joint_direct_sdk.py \
  --hdf5 /home/ubuntu/lz/tcb_pi05_pipeline/src/tcb_pi05/double_pipeline/umi/pika_data/0-26-07-13/episode0/data.hdf5 \
  --mode joint
```

末端位姿模式 dry-run：

```bash
cd /home/ubuntu/lz/tcb_pi05_pipeline/src/tcb_pi05/double_pipeline/umi
/home/ubuntu/miniconda3/envs/tl_lerobot/bin/python replay_hdf5_joint_direct_sdk.py \
  --hdf5 /home/ubuntu/lz/tcb_pi05_pipeline/src/tcb_pi05/double_pipeline/umi/pika_data/0-26-07-13/episode0/data.hdf5 \
  --mode eef
```

真机回放前先启动 direct-SDK 链路。`DIRECT_REPLAY_INPUT_ONLY=1` 会只启动 direct-SDK 控制节点，不启动真实 VR 输入源。关节回放入口默认会把每个控制周期的最大关节追踪步长限制为 `3deg`，避免第一帧离当前关节太远时直接大跳：

```bash
cd /home/ubuntu/lz/spacemouse_ros2
DIRECT_REPLAY_INPUT_ONLY=1 ./start_tlibot_tcb705_dual_vr_direct_sdk.sh
```

需要更慢时可以进一步降低：

```bash
cd /home/ubuntu/lz/spacemouse_ros2
DIRECT_REPLAY_INPUT_ONLY=1 \
DIRECT_ABSOLUTE_JOINT_MAX_STEP_DEG=1.0 \
./start_tlibot_tcb705_dual_vr_direct_sdk.sh
```

确认安全后另开终端执行短窗口回放：

```bash
cd /home/ubuntu/lz/tcb_pi05_pipeline/src/tcb_pi05/double_pipeline/umi
/home/ubuntu/miniconda3/envs/tl_lerobot/bin/python replay_hdf5_joint_direct_sdk.py \
  --hdf5 /home/ubuntu/lz/tcb_pi05_pipeline/src/tcb_pi05/double_pipeline/umi/pika_data/0-26-07-13/episode0/data.hdf5 \
  --mode joint \
  --start-frame 0 \
  --max-frames 300 \
  --execute
```

末端位姿短窗口回放：

```bash
cd /home/ubuntu/lz/tcb_pi05_pipeline/src/tcb_pi05/double_pipeline/umi
/home/ubuntu/miniconda3/envs/tl_lerobot/bin/python replay_hdf5_joint_direct_sdk.py \
  --hdf5 /home/ubuntu/lz/tcb_pi05_pipeline/src/tcb_pi05/double_pipeline/umi/pika_data/0-26-07-13/episode0/data.hdf5 \
  --mode eef \
  --start-frame 0 \
  --max-frames 300 \
  --execute
```

确认短窗口安全后再去掉 `--max-frames` 回放整段。默认会按 HDF5 里的左右夹爪开度同步回放夹爪；如果只想回放手臂、夹爪保持打开，额外加 `--no-apply-gripper`。

### 从 LeRobot 末端位姿数据集回放

当前默认使用双臂四元数 `wxyz` 的 EEF 数据集。它和关节角 clean-v1 保持相同的
580 个 episode、帧数和视频；原始记录中的位姿跳变会保留，不做平滑或删除。
如果需要重新从 HDF5 生成该数据集：

```bash
cd /home/ubuntu/lz/tcb_pi05_pipeline/src/tcb_pi05/double_pipeline/umi

/home/ubuntu/miniconda3/envs/tl_lerobot/bin/python convert_hdf5_eef_to_lerobot_v3.py \
  --source-dataset /home/ubuntu/lz/tcb_pi05_pipeline/data/lerobot_v3/dual_arm_fold_shorts_joint_target_state16_top140_clean_v1 \
  --hdf5-root /home/ubuntu/lz/tcb_pi05_pipeline/src/tcb_pi05/double_pipeline/umi/pika_data \
  --output-root /home/ubuntu/lz/tcb_pi05_pipeline/data/lerobot_v3/dual_arm_fold_shorts_eef_quaternion_state16_top140_clean_v1 \
  --rotation-representation quaternion \
  --workers 8
```

检查转换后的 LeRobot EEF 数据集：

```bash
cd /home/ubuntu/lz/tcb_pi05_pipeline/src/tcb_pi05/double_pipeline/umi

/home/ubuntu/miniconda3/envs/tl_lerobot/bin/python replay_lerobot_eef_direct_sdk.py \
  --dataset-root /home/ubuntu/lz/tcb_pi05_pipeline/data/lerobot_v3/dual_arm_fold_shorts_eef_quaternion_state16_top140_clean_v1 \
  --episode 0 \
  --max-frames 300 \
  --feedback-report /home/ubuntu/lz/tcb_pi05_pipeline/runs/eef_replay/episode0_300_report.json
```

默认只做 dry-run，检查数据合同、位姿连续性和最大单步 EEF 跳变，不会发 ROS 指令。
大步长默认只告警但仍保留并回放；如果要将它改成严格拒绝，添加
`--reject-large-steps`。旧参数 `--allow-large-steps` 仍兼容。
确认统计值后，先启动只含 direct-SDK 控制节点的链路：

```bash
cd /home/ubuntu/lz/spacemouse_ros2
DIRECT_REPLAY_INPUT_ONLY=1 ./start_tlibot_tcb705_dual_vr_direct_sdk.sh
```

上面的 direct-SDK 默认仍有绝对位姿/关节单步安全限制；如果这次要观察记录跳变是否原样送入控制链，
启动时显式关闭绝对位姿限制（真机前必须确认安全）：

```bash
cd /home/ubuntu/lz/spacemouse_ros2
DIRECT_REPLAY_INPUT_ONLY=1 \
DIRECT_ABSOLUTE_POSE_MAX_STEP_M=0 \
DIRECT_ABSOLUTE_POSE_MAX_ROT_STEP_RAD=0 \
./start_tlibot_tcb705_dual_vr_direct_sdk.sh
```

另开终端执行短窗口真机回放：

```bash
cd /home/ubuntu/lz/tcb_pi05_pipeline/src/tcb_pi05/double_pipeline/umi

/home/ubuntu/miniconda3/envs/tl_lerobot/bin/python replay_lerobot_eef_direct_sdk.py \
  --dataset-root /home/ubuntu/lz/tcb_pi05_pipeline/data/lerobot_v3/dual_arm_fold_shorts_eef_quaternion_state16_top140_clean_v1 \
  --episode 0 \
  --max-frames 300 \
  --feedback-report /home/ubuntu/lz/tcb_pi05_pipeline/runs/eef_replay/episode0_300_report.json \
  --execute
```

脚本默认按 `observation.state[0] + action[0:]` 重建绝对末端轨迹；当前默认 16D 数据合同是双臂各
`xyz + quaternion(wxyz) + gripper`。为兼容现有 direct-SDK 输入话题，脚本发送前将四元数转换为
`xyz + roll/pitch/yaw + gripper`，但不改变记录的轨迹跳变。`--execute` 后会发布到
`/left|right/rollout/eef_pose_absolute_raw`，由 direct-SDK 节点内部执行 EEF→IK→servoJ。
如果 direct-SDK 状态反馈话题可用，报告还会记录每帧末端位置误差和姿态误差。

## 启动顺序

### VR direct-SDK 采集

1. 启动 VR 双臂遥操：

```bash
cd /home/ubuntu/lz/spacemouse_ros2
./start_tlibot_tcb705_dual_vr_direct_sdk.sh
```

默认会以 `DIRECT_STATE_PUBLISH_HZ=30.0` 发布：

```text
/tlibot_vr_direct_sdk/current_joint_states
/tlibot_vr_direct_sdk/arm_pose_left
/tlibot_vr_direct_sdk/arm_pose_right
```

2. 启动双夹爪：

```bash
cd /home/ubuntu/lz/gripper/gripper_fh/fd_manipulator_cpp_pkg_double_hands
source /opt/ros/jazzy/setup.bash
source /home/ubuntu/lz/gripper/gripper_single/install/setup.bash
./start_dual_grippers.sh
```

默认夹爪串口按当前工程约定：

```text
左夹爪 /dev/ttyUSB0
右夹爪 /dev/ttyUSB1
```

默认会以 `GRIPPER_OPENING_HZ=30.0` 轮询并发布：

```text
/fd_robot/manipulator/left_current_opening_left
/fd_robot/manipulator/right_current_opening_right
```

3. 查看 RealSense serial：

```bash
cd /home/ubuntu/lz/tcb_pi05_pipeline/src/tcb_pi05/double_pipeline/umi
./start.sh --list-devices
```

4. 当前只连接 1 个 D405 + 1 个 D455 时，先启动两相机调试模式：

```bash
cd /home/ubuntu/lz/tcb_pi05_pipeline/src/tcb_pi05/double_pipeline/umi
CAMERA_PRESET=two_camera_debug \
GLOBAL_D455_SERIAL=<D455_SERIAL> \
LEFT_D405_SERIAL=<D405_SERIAL> \
./start.sh
```

对应采集也用两相机调试 preset：

```bash
cd /home/ubuntu/lz/tcb_pi05_pipeline/src/tcb_pi05/double_pipeline/umi
CAMERA_PRESET=two_camera_debug ./TL_record.sh double
```

5. 第二个 D405 接上后，启动完整三相机：

```bash
cd /home/ubuntu/lz/tcb_pi05_pipeline/src/tcb_pi05/double_pipeline/umi
GLOBAL_D455_SERIAL=<D455_SERIAL> \
LEFT_D405_SERIAL=<LEFT_D405_SERIAL> \
RIGHT_D405_SERIAL=<RIGHT_D405_SERIAL> \
./start.sh
```

完整三相机采集入口：

```bash
cd /home/ubuntu/lz/tcb_pi05_pipeline/src/tcb_pi05/double_pipeline/umi
./TL_record.sh double
```

### 同构臂 tl_driver 采集

1. 确认 VR direct-SDK 脚本已经停止，然后启动同构臂控制链：

```bash
cd /home/ubuntu/lz/spacemouse_ros2
./start_tlibot_tcb705_dual_isomorphic_driver.sh
```

2. 启动双夹爪和相机，步骤与 VR 采集相同。

3. 使用同构臂专用采集入口：

```bash
cd /home/ubuntu/lz/tcb_pi05_pipeline/src/tcb_pi05/double_pipeline/umi
./TL_record_isomorphic.sh double
```

同构臂采集关键检查命令：

```bash
source /opt/ros/jazzy/setup.bash
ros2 topic hz /tl_driver/current_joint_states
ros2 topic hz /isomorphic_capture/arm_pose_left
ros2 topic hz /isomorphic_capture/arm_pose_right
ros2 topic hz /fd_robot/manipulator/left_current_opening_left
ros2 topic hz /fd_robot/manipulator/right_current_opening_right
```

VR 采集关键检查命令：

```bash
source /opt/ros/jazzy/setup.bash
ros2 topic hz /tlibot_vr_direct_sdk/current_joint_states
ros2 topic hz /tlibot_vr_direct_sdk/arm_pose_left
ros2 topic hz /tlibot_vr_direct_sdk/arm_pose_right
ros2 topic hz /fd_robot/manipulator/left_current_opening_left
ros2 topic hz /fd_robot/manipulator/right_current_opening_right
ros2 topic hz /global_camera/color/image_raw
ros2 topic hz /left_wrist_camera/color/image_raw
ros2 topic hz /right_wrist_camera/color/image_raw
```

采集输出默认写到：

```bash
/home/ubuntu/lz/tcb_pi05_pipeline/src/tcb_pi05/double_pipeline/umi/pika_data
```

## 双臂叠衣服：HDF5 -> LeRobot -> 训练 -> 离线推理检查

当前双臂训练数据主链路使用 joint target，不走 `junnan` 的单臂 EEF 增量推理格式。

1. 先把 `pika_data/*/episode*/data.hdf5` 转成 LeRobot v3：

```bash
cd /home/ubuntu/lz/tcb_pi05_pipeline/src/tcb_pi05/double_pipeline/umi

/home/ubuntu/miniconda3/envs/tl_lerobot/bin/python convert_to_lerobot_v3_joint_delta.py \
  --dataset-dir /home/ubuntu/lz/tcb_pi05_pipeline/src/tcb_pi05/double_pipeline/umi/pika_data \
  --gripper-median-window 3 \
  --gripper-max-step-raw 0 \
  --gripper-lowpass-alpha 1.0
```

默认 LeRobot 输出：

```text
/home/ubuntu/lz/tcb_pi05_pipeline/data/lerobot_v3/dual_arm_fold_clothes_joint_target_state16
```

数据合同：

```text
observation.state = left_j1..left_j7, left_gripper, right_j1..right_j7, right_gripper
action            = next-frame left_j1..left_j7, left_gripper, right_j1..right_j7, right_gripper
```

### 绝对末端位姿 + 四元数数据集

如果要从同一批 `data.hdf5` 生成末端位姿版本，使用独立转换器，不会覆盖上面的关节数据集：

```bash
cd /home/ubuntu/lz/tcb_pi05_pipeline

/home/ubuntu/miniconda3/envs/tl_lerobot/bin/python \
  src/tcb_pi05/double_pipeline/umi/convert_to_lerobot_v3_eef_quaternion.py \
  --dataset-dir src/tcb_pi05/double_pipeline/umi/pika_data \
  --gripper-median-window 3 \
  --gripper-max-step-raw 0 \
  --gripper-lowpass-alpha 1.0 \
  --decode-workers 3 \
  --image-writer-threads 8
```

默认输出：

```text
/home/ubuntu/lz/tcb_pi05_pipeline/data/lerobot_v3/dual_arm_fold_clothes_eef_quaternion_state16
```

数据合同为双臂各 `xyz + qw,qx,qy,qz + gripper`，总维度 16：

```text
observation.state = 当前帧绝对左/右末端位姿 + 夹爪开度
action            = 下一帧绝对左/右末端位姿 + 夹爪开度
四元数顺序        = qw, qx, qy, qz（单位四元数，并做相邻帧符号连续化）
```

转换器只读 HDF5；三路相机视频解码使用 `--decode-workers` 并行线程，LeRobot 视频写入使用 `--image-writer-threads`。可先用单个 episode 做检查：

```bash
/home/ubuntu/miniconda3/envs/tl_lerobot/bin/python \
  src/tcb_pi05/double_pipeline/umi/convert_to_lerobot_v3_eef_quaternion.py \
  --dataset-dir src/tcb_pi05/double_pipeline/umi/pika_data \
  --episode-index 0 --dry-run
```

输出目录的 `meta/eef_quaternion_contract.json` 保存字段顺序和转换语义，避免后续把绝对位姿误当成增量动作。

2. 检查转换后的 LeRobot 数据：

```bash
cd /home/ubuntu/lz/tcb_pi05_pipeline/src/tcb_pi05/double_pipeline/umi

/home/ubuntu/miniconda3/envs/tl_lerobot/bin/python inspect_lerobot_v3_joint_target.py \
  --dataset-root /home/ubuntu/lz/tcb_pi05_pipeline/data/lerobot_v3/dual_arm_fold_clothes_joint_target_state16 \
  --episodes 0 \
  --rows 2
```

3. 训练 smoke test：

```bash
cd /home/ubuntu/lz/tcb_pi05_pipeline/src/tcb_pi05/double_pipeline/umi

MODE=smoke ../train_pi05_lora_dual_arm.sh
```

正式训练示例：

```bash
cd /home/ubuntu/lz/tcb_pi05_pipeline/src/tcb_pi05/double_pipeline/umi

MODE=full \
BATCH_SIZE=2 \
STEPS=100000 \
../train_pi05_lora_dual_arm.sh
```

训练输出默认在：

```text
/home/ubuntu/lz/tcb_pi05_pipeline/outputs/lerobot/pi05_tcb705_dual_fold_clothes_state16_30hz_<mode>_<time>
```

4. 离线推理检查 checkpoint：

```bash
cd /home/ubuntu/lz/tcb_pi05_pipeline/src/tcb_pi05/double_pipeline/umi

/home/ubuntu/miniconda3/envs/lerobot_pi05/bin/python ../offline_infer_check_dual_arm.py \
  --checkpoint /home/ubuntu/lz/tcb_pi05_pipeline/outputs/lerobot/<run_name>/checkpoints/last/pretrained_model \
  --dataset-root /home/ubuntu/lz/tcb_pi05_pipeline/data/lerobot_v3/dual_arm_fold_clothes_joint_target_state16 \
  --episodes 0 \
  --stride 30 \
  --max-frames 60
```

`junnan` 当前三份脚本是旧单臂 8D EEF 增量推理链路：

```text
junnan/policy_server.py
junnan/infer_bridge_node.py
junnan/tianchain_arm_control_node.py
```

它们不能直接用于当前双臂叠衣服 joint-target 数据。真实机器人推理还需要新写双臂 joint-target 控制桥，把模型输出的 16D action 发到 TCB705 direct-SDK 或确认后的双臂 joint trajectory 控制入口。

如需改输出根目录：

```bash
TCB705_UMI_DATA_PATH=/home/ubuntu/lz/tcb_pi05_pipeline/data/hdf5_data ./TL_record.sh double
```
