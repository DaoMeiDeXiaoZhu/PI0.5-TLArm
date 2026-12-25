# TCB705 双臂 SDK 推理

这是一个独立于现有 ROS/replay 推理链的新工程。它保留 `umi-chunk` 的推理节奏：

```text
读取双臂状态 + 三路图像 -> Pi0.5 预测 action chunk
                              -> 仅执行前 N 步
                              -> 执行完毕后才读取新观测并重新推理
```

所有硬件 I/O 都直接使用各自 SDK，不发布或订阅现有 ROS 话题：

- 两个 TCB705：22.07 `nrc_interface`，6001/7000 端口，`servoJ`。
- 三个 RealSense：官方 `pyrealsense2`。
- 两个 Pika/Inspire 夹爪：`/home/ubuntu/lz/gripper` 中 `GripperInspire` 所用的串口协议（不启动其 ROS 驱动）。

模型推理和硬件桥分成两个进程，避免 Pi0.5 的 Python 3.12 环境与机械臂 SDK 的 Python 3.10 扩展相互污染。

## 首次配置

编辑 [config/default.json](config/default.json)，必须填写三台相机的 `serial`。角色必须与训练数据完全一致：

- `global` -> `observation.images.global`
- `left_wrist` -> `observation.images.left_wrist`
- `right_wrist` -> `observation.images.right_wrist`

夹爪端口默认沿用当前双夹爪配置：左 `/dev/ttyUSB0`，右 `/dev/ttyUSB1`。如枚举顺序变化，只改此配置，不改代码。

当前两台 D405 同挂在 USB 2.0 控制器，因此默认腕部流为 `640x480@15`，全局 D455 保持 `640x480@30`。三路图像进入模型前默认使用训练一致的 `pi05_pad`：全局先 crop，随后所有画面等比例缩放并补黑边到 `224x224`；不要改回直接拉伸。15 FPS 足够 5 Hz 的推理；不要把两台 D405 同时恢复为 30 FPS，除非把其中一台改接到独立 USB 3.0 控制器。

三机启动时会先确认 D455 已出帧，再依次启动左右腕部相机；每个首帧有 `10 秒 × 3 次` 等待，失败后还会完整关闭、等待 3 秒并重新打开该相机，最多 3 次。若 D455 仍失败，请重新插拔其 USB 3.0 线缆或换独立 USB 3.0 端口；错误会明确给出相机角色、序列号与实际 profile。

本工程已经将 bridge 所需的 `pyzmq` 和官方 `pyrealsense2` 安装到项目私有目录 `.python_bridge/`，启动脚本会自动加入 `PYTHONPATH`。Pi0.5 环境的 `pyzmq` 也已补齐。若复制工程到另一台机器，再安装：

```bash
# Bridge Python（默认 /usr/bin/python3；安装到工程私有目录）
python3 -m pip install --target /home/ubuntu/lz/sjn/tcb705_dual_sdk_infer/.python_bridge pyrealsense2 pyzmq

# SDK Python（默认 xrobotoolkit310）
/home/ubuntu/miniconda3/envs/xrobotoolkit310/bin/python -m pip install pyserial

# Pi0.5 Python（默认 lerobot_pi05）
/home/ubuntu/miniconda3/envs/lerobot_pi05/bin/python -m pip install pyzmq
```

机械臂 SDK 路径、当前 033k checkpoint、数据集、tokenizer 和 TCB705 IP 已写入默认配置；均可用环境变量覆盖。

## 运行

先做只加载模型和 SDK 依赖的静态检查：

```bash
cd /home/ubuntu/lz/sjn/tcb705_dual_sdk_infer
./check_environment.sh
```

默认是干跑：仍会连接三台相机、两个机械臂和两个夹爪以读取真实观测，但绝不会调用 `set_servoJ_pos` 或夹爪移动命令。

```bash
cd /home/ubuntu/lz/sjn/tcb705_dual_sdk_infer
STEPS=100 EXECUTION_HORIZON=1 ./start_inference.sh
```

推理时查看三路画面（显示的是**裁剪并缩放后实际送入模型的 224x224 图像**）：

```bash
SHOW_CAMERAS=true STEPS=100 ./start_inference.sh
```

按 `q` 或 `Esc` 会退出推理。当前裁剪与数据处理保持一致：全局相机裁剪 `0,140,640,340`，左右腕部相机不裁剪；三个画面随后统一缩放为 `224x224`。

真机执行需要显式通过离线门禁；默认限制每个关节每步最多 1 度：

```bash
cd /home/ubuntu/lz/sjn/tcb705_dual_sdk_infer
DRY_RUN=false OFFLINE_GATE_PASSED=true APPLY_GRIPPER=true \
STEPS=2000 CONTROL_HZ=5 EXECUTION_HORIZON=1 MAX_JOINT_STEP_DEG=1 \
./start_inference.sh
```

不要同时启动下面的旧 direct-SDK/replay 链，因为它会占用同一对机械臂的 SDK 6001/7000 端口：

```bash
/home/ubuntu/lz/spacemouse_ros2/start_tlibot_tcb705_dual_vr_direct_sdk.sh
```

### CuRobo 自碰撞门

原 `start_inference.sh` 默认不变。使用 [start_inference_curobo.sh](start_inference_curobo.sh) 可启用与 VR 采集相同的两份 TCB705 碰撞 YAML：每个即将发送的 `servoJ` 关节目标都先通过 CuRobo 自碰撞计算。若某一步被拒绝或 CuRobo 运行时调用出错，拒绝步及其后续动作都不会发送；推理会保留当前机械臂状态、重新取三路图像并重新预测，直到出现可通过检测的轨迹才继续执行。

```bash
cd /home/ubuntu/lz/sjn/tcb705_dual_sdk_infer

# 先干跑验证 CuRobo、相机、模型和关节目标，不发送机械臂或夹爪动作
STEPS=100 EXECUTION_HORIZON=8 ./start_inference_curobo.sh

# 真机：仍需要正常的离线门禁
DRY_RUN=false OFFLINE_GATE_PASSED=true APPLY_GRIPPER=true \
STEPS=2000 CONTROL_HZ=5 EXECUTION_HORIZON=8 MAX_JOINT_STEP_DEG=1 \
./start_inference_curobo.sh
```

默认使用 `/home/ubuntu/miniconda3/envs/curobo_vr/bin/python`、`/home/ubuntu/lz/curobo` 及 VR 已验证的 `left_tcb705_collision.yml` / `right_tcb705_collision.yml`。启动前会先做 CuRobo/CUDA 预检，再连接机械臂。首次加载碰撞模型可能需要几十秒。

这两份 YAML 是**每条机械臂自身**的碰撞球模型，因此当前门控只覆盖左臂自碰撞和右臂自碰撞；不包含双臂之间、夹爪、衣物、桌面或环境障碍物的碰撞。普通 `start_inference.sh` 不会启动或依赖 CuRobo。

### 推理前夹爪初始化

真机推理（`DRY_RUN=false`）会在相机、策略循环启动前，先让左 Pika 夹爪闭合一次，再让左右夹爪同步执行“张开 → 闭合 → 张开”。每个位置默认保持 1 秒，最终停在张开位置；这个初始化与 `APPLY_GRIPPER` 无关，后者只控制模型动作是否继续控制夹爪。`DRY_RUN=true` 时不发送任何初始化夹爪命令。

如需关闭该流程，将 `config/default.json` 的 `grippers.initialize_before_inference` 改为 `false`；三个停留时间分别是 `initialize_open_wait_sec`、`initialize_close_wait_sec` 和 `initialize_final_open_wait_sec`。

## Official RTC + DAgger 人工接管

使用隔离启动器，不要同时启动旧 `start_hybrid.sh`、VR direct-SDK、普通推理或
`tl_driver`：

```bash
cd /home/ubuntu/lz/sjn/tcb705_dual_sdk_infer
VALIDATE_ONLY=true ./start_inference_eef_official_rtc_dagger.sh

# 与 official RTC 相同，默认 DRY_RUN=true；实机前仍需通过离线检查。
DRY_RUN=false OFFLINE_GATE_PASSED=true \
  ./start_inference_eef_official_rtc_dagger.sh
```

该入口默认运行 `STEPS=20000`，并设置 `SHOW_CAMERAS=true` 打开三路相机预览；
需要短测时仍可在命令前临时覆盖，例如 `STEPS=300`。

- 左、右控制器 grip 分别接管左、右臂；另一侧继续执行 RTC 策略。
- 松开后保留 0.25 秒释放宽限，再从新状态交还策略。
- VR UDP 丢失超过 0.5 秒时保持当前位置，不会自动执行旧策略队列；收到明确的
  松开信号后才交还策略。
- 每次人/策略归属变化都会丢弃尚未执行的 100 Hz 队列并从最后已发送目标重锚。
- VR 与 RTC 合并后的目标仍走 CuRobo、关节极限、100 Hz 重采样和 LocalMotion；
  `sdk_worker.py` 仍是唯一机械臂写入者。

## 数据回放与 VR 采集 LocalMotion

新增隔离入口 `replay_hdf5_local_motion.sh`（支持 joint 和 HDF5 xyz+RPY EEF）和
`start_vr_capture_local_motion.sh`。两者保留原发布/采集代码，只把机械臂最终执行
接到统一的 CuRobo、低通、三次 Hermite 和 arms-only SDK 接口。先运行：

```bash
VALIDATE_ONLY=true ./replay_hdf5_local_motion.sh --mode joint
VALIDATE_ONLY=true ./replay_hdf5_local_motion.sh --mode eef
VALIDATE_ONLY=true ./start_vr_capture_local_motion.sh
```

完整前置条件和真机命令见 `REPLAY_CAPTURE_LOCAL_MOTION.md`。

## 双臂回零

`go_home_dual.sh` 不启动模型、相机、VR 或夹爪；它直接使用 NRC SDK 将双臂同步插补到本项目独立的回零文件 `config/reset_pose_left_infer.json` 和 `config/reset_pose_right_infer.json`：左 `[0,0,0,0,0,-15,-90]°`，右 `[0,0,0,0,0,-15,+90]°`。修改这两份文件不会影响 VR 流程。先查看当前关节和计划，不运动：

```bash
./go_home_dual.sh
```

确认机械臂工作区清空、没有其他 direct-SDK 程序后，按 VR 遥操相同的默认速度执行回零：10 秒线性插值、100 Hz（每步最大 1° 的限制只会在必要时进一步减速）：

```bash
EXECUTE=true DURATION_SEC=10 HOME_HZ=100 MAX_STEP_DEG=1 ./go_home_dual.sh
```

`DURATION_SEC` 现在会实际传入回零程序；此前该环境变量未生效。`EXECUTE=true` 会立即开始回零，不再要求输入确认。默认回零后保持伺服上电；仅当确实需要下电时加 `POWER_OFF_AFTER=true`。夹爪始终不动作。

## 重要参数

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `DRY_RUN` | `true` | `true` 时只读状态/图像和跑模型，绝不发运动命令。 |
| `OFFLINE_GATE_PASSED` | `false` | 真机运动必须设为 `true`。 |
| `CONTROL_HZ` | `5` | chunk 内命令发送频率。 |
| `EXECUTION_HORIZON` | `1` | 每个推理 chunk 实际执行的前 N 步；执行完后才重新推理。 |
| `MAX_JOINT_STEP_DEG` | `1` | 相对于每次实时读取关节角的最大关节步长。 |
| `APPLY_GRIPPER` | `false` | 是否向 Pika 串口发送夹爪动作。 |
| `CHECKPOINT` | `721joint/033000` | 可替换为另一个**同一 16D 绝对关节契约**的 checkpoint。 |

运行记录会写入 `runs/<timestamp>/rollout.jsonl` 与 `run_config.json`。每条记录保存原始首步动作、被限幅后的动作、相机帧时间和执行耗时，方便先排查“模型输出”还是“SDK 实际执行”。
