# TCB705 双臂 VR + cuRobo 并行测试入口

这个目录新增了一条独立的 VR 遥操作路径。原来的
`start_tlibot_tcb705_dual_vr_direct_sdk.sh`、旧 IK 文件和旧 SDK 链路没有修改。

## 控制链

```text
XRoboToolkit
  -> UDP 127.0.0.1:17051
  -> /left|right/rollout/vr_controller_pose_raw
  -> cuRobo GPU IK
  -> 22.07 NRC SDK Python-3.10 worker
  -> direct SDK servoJ
```

cuRobo 版本继续发布原来的采集状态话题：

- `/tlibot_vr_direct_sdk/current_joint_states`
- `/tlibot_vr_direct_sdk/arm_pose_left`
- `/tlibot_vr_direct_sdk/arm_pose_right`

因此现有 UMI/数据采集配置不需要切换话题。

## 启动

先确保没有运行旧 VR direct-SDK 入口，也不要同时运行 `tl_driver`，然后执行：

```bash
cd /home/ubuntu/lz/spacemouse_ros2
bash ./start_tlibot_tcb705_dual_vr_curobo.sh
```

旧流程仍然使用：

```bash
bash ./start_tlibot_tcb705_dual_vr_direct_sdk.sh
```

## 第一版的边界

当前适配使用现有 `dual_tcb705.urdf` 做 cuRobo 运动学模型，启用：

- 当前关节状态作为 IK seed
- 速度正则和加速度正则
- VR 位姿低通、目标步长限制、关节步长限制
- 原有 22.07 SDK、夹爪话题、reset 话题和采集状态话题

当前没有启用碰撞球和场景避障。原因是 TCB705 的碰撞球/自碰撞忽略矩阵还没有经过实机前的独立校验，第一版先用于比较 VR 跟手性、抖动和 IK 分支连续性。

## 环境要求

cuRobo 需要可工作的 NVIDIA CUDA 驱动/GPU。启动时会先做 CUDA 检查，失败时不会连接机械臂；旧 VR 入口不受影响。

推荐变量：

```bash
export CUROBO_CONDA_ENV=tl_lerobot
export CUROBO_ROOT=/home/ubuntu/lz/curobo
export VR_PUBLISH_HZ=90
export CUROBO_VR_CONTROL_HZ=90
export CUROBO_VR_STATE_PUBLISH_HZ=90
export CUROBO_VR_RESET_HZ=90
export CUROBO_VR_NUM_SEEDS=4
export CUROBO_VR_VELOCITY_REG=1.0
export CUROBO_VR_ACCELERATION_REG=10.0
# CUDA graph capture is disabled by default for the ROS multi-threaded test path.
# Only enable it after a stable run and single-threaded access has been verified.
export CUROBO_VR_USE_CUDA_GRAPH=0
```

## 下一步：离线碰撞模型

90 Hz 实机路径已经完成稳定性验证。下一步的碰撞模型目前只作为独立离线资产，
不会自动改变默认遥操行为。碰撞几何文件为：

```text
tl_robot_description/urdf/dual_tcb705_collision.urdf
```

在有 NVIDIA GPU 的 `curobo_vr` 环境中生成 sphere 配置：

```bash
conda activate curobo_vr
cd /home/ubuntu/lz/spacemouse_ros2
python tl_kinematics/tools/build_dual_tcb705_curobo_collision.py
```

脚本会生成左右两个 7 自由度配置：

```text
tl_kinematics/config/curobo/left_tcb705_collision.yml
tl_kinematics/config/curobo/right_tcb705_collision.yml
```

这两个 YAML 需要先离线检查球体覆盖和自碰撞忽略矩阵，检查通过后再接入
cuRobo VR runtime；当前 90 Hz kinematics-only 路径不受影响。

先执行无 ROS、无 SDK、无机械臂连接的 GPU 预检：

```bash
conda activate curobo_vr
export CUROBO_ROOT=/home/ubuntu/lz/curobo
export PYTHONPATH=/home/ubuntu/lz/curobo:$PYTHONPATH
cd /home/ubuntu/lz/spacemouse_ros2
python tl_kinematics/tools/validate_tcb705_curobo_collision.py
```

预检通过后，碰撞模式才通过以下变量显式打开；不设置这些变量时仍是默认的
90 Hz kinematics-only 模式：

```bash
export CUROBO_VR_ENABLE_SELF_COLLISION=1
export CUROBO_VR_LEFT_COLLISION_CONFIG=/home/ubuntu/lz/spacemouse_ros2/tl_kinematics/config/curobo/left_tcb705_collision.yml
export CUROBO_VR_RIGHT_COLLISION_CONFIG=/home/ubuntu/lz/spacemouse_ros2/tl_kinematics/config/curobo/right_tcb705_collision.yml
```
