# PI0.5-TLArm

**用两台天链 TCB705 机械臂折叠衣物。** 项目覆盖 VR 遥操作采集、三路相机数据同步、LeRobot 数据转换、π₀.₅ 微调和双臂真机推理。

[![双臂抓住衣物两侧并提起对齐，点击查看完整演示](media/preview.jpg)](media/PI0.5-TLArm.mp4)

[查看真机演示 · 27 秒 · 720p](media/PI0.5-TLArm.mp4) · [下载 MP4](https://github.com/DaoMeiDeXiaoZhu/PI0.5-TLArm/raw/refs/heads/main/media/PI0.5-TLArm.mp4)

## 从示教到执行

| 阶段 | 工作内容 | 代码入口 |
| --- | --- | --- |
| 示教 | VR 遥操，记录全局、左腕和右腕画面及双臂状态 | [遥操](lz/spacemouse_ros2/) · [采集](lz/tcb_pi05_pipeline/src/tcb_pi05/double_pipeline/umi/TL_record.sh) |
| 数据准备 | 同步传感器数据，保存 HDF5，按动作表示转换数据集 | [转换与检查](lz/tcb_pi05_pipeline/src/tcb_pi05/double_pipeline/umi/) · [批处理](Desktop/训练脚本整理/) |
| 训练 | 基于 LeRobot 微调 π₀.₅，支持双臂 LoRA 训练 | [训练脚本](lz/tcb_pi05_pipeline/src/tcb_pi05/double_pipeline/train_pi05_lora_dual_arm.sh) · [LeRobot 源码](lz/pi_lerobot_demo/code/lerobot/) |
| 推理 | 策略服务生成动作序列，执行桥通过 SDK 控制双臂 | [真机推理](lz/sjn/tcb705_dual_sdk_infer/) · [推理加速](pi05_quant/) |
| 纠错与再训练 | DAgger 人工接管、轨迹标注和在线学习实验 | [标注工具](rollout_annotation/) · [RL 分支](lz/recap_fork/lerobot_tcb705/) |

## 环境与外部依赖

目标系统为 Linux x86_64。采集脚本默认使用 ROS 2 Jazzy，训练需要可用的 CUDA 环境。原机的 [Conda 和 pip 环境清单](学习指南/environments/) 按用途分开保存。安装前检查本地路径、驱动和 PyTorch 版本。

| 环境 | 用途 |
| --- | --- |
| lerobot_pi05 | Python 3.12，策略训练与推理 |
| tl_lerobot | 数据处理与训练辅助工具 |
| xrobotoolkit310 | Python 3.10，VR 接入与 SDK |
| curobo_vr | 运动学和碰撞检查 |

仓库不含训练数据、模型权重、分词器文件、预编译动态库和运行日志。按所用功能准备以下依赖。

- **模型**　按模型提供方的许可获取 π₀.₅ 基础模型与匹配的 PaliGemma 分词器。推理需要完整的微调目录，包括权重、策略配置、预处理和反归一化参数。
- **硬件**　按实际设备安装天链 22.07 SDK、夹爪驱动、RealSense 驱动和 XRoboToolkit PC 服务。按 Python 版本安装或编译对应的绑定，包括 `_nrc_host.so`、XRoboToolkit 和 TRAC-IK 扩展。
- **本地配置**　将脚本中的 `/home/ubuntu`、Conda 位置、训练服务器和设备参数改为本机值。示例中的 `192.0.2.*`、`198.51.100.*` 和 `9000000000xx` 为占位地址和相机序列号。夹爪 CAN 接口需在本机配置权限，不要将密码写进源码。

## 运行指南

以下命令从仓库根目录执行。先检查路径和依赖，再分别启动需要的环节。

```bash
git clone https://github.com/DaoMeiDeXiaoZhu/PI0.5-TLArm.git
cd PI0.5-TLArm
D=lz/tcb_pi05_pipeline/src/tcb_pi05/double_pipeline
I=lz/sjn/tcb705_dual_sdk_infer
```

### 1. 采集示教

检查 [VR 采集配置](lz/tcb_pi05_pipeline/src/tcb_pi05/double_pipeline/umi/datatools/capture_config_VR.yaml)。确认三路图像与左右臂状态话题均已发布，设置采集输出目录。

```bash
TCB705_UMI_DATA_PATH="$HOME/folding-data" CAMERA_PRESET=three_camera \
  bash "$D/umi/TL_record.sh" double
```

先录一条短轨迹，检查图像时间戳、左右腕顺序和夹爪开度，再批量采集。关节目标和末端位姿对应不同的动作定义。转换、训练和推理必须使用一致的定义。

### 2. 双臂训练

下面以关节目标为例。状态为左臂 7 个关节、左夹爪、右臂 7 个关节、右夹爪，共 16 维。动作是下一帧的双臂目标。准备含 `meta/info.json` 的 LeRobot 数据集后，在已配置依赖的环境中执行。

```bash
conda activate lerobot_pi05
python -m pip install -e ./lz/pi_lerobot_demo/code/lerobot
# 训练脚本从 pipeline/code/lerobot/src 查找源码
mkdir -p lz/tcb_pi05_pipeline/code
ln -sT "$PWD/lz/pi_lerobot_demo/code/lerobot" lz/tcb_pi05_pipeline/code/lerobot

MODE=smoke CONDA_SH="$(conda info --base)/etc/profile.d/conda.sh" \
  DATASET_ROOT=/path/to/lerobot_dataset \
  POLICY_PATH=/path/to/pi05_base \
  bash "$D/train_pi05_lora_dual_arm.sh"
```

首次创建源码链接即可。默认短跑为 20 步，检查数据加载、损失和输出后再切换到 `MODE=full`。末端位姿训练和服务器任务另见 [服务器训练脚本](Desktop/训练脚本整理/2_服务器训练/)。

### 3. 真机推理与接管

> **真机启动脚本可能直接驱动机械臂。** 先离线核对动作单位、关节限位、回零位姿、标定与相机顺序。确认急停可用、工作区无人且只有一个驱动进程控制机械臂后，再进行低速测试。

1. 在 [推理配置](lz/sjn/tcb705_dual_sdk_infer/config/default.json) 中设置模型、分词器、左右臂 IP、相机序列号及裁剪参数。同步检查启动脚本中覆盖配置的环境变量。
2. 阅读 [SDK 推理说明](lz/sjn/tcb705_dual_sdk_infer/README.md)，按所用模型选择执行桥。关节目标入口为 `$I/start_inference.sh`。末端位姿 RTC 的实现见 [策略服务](lz/sjn/tcb705_dual_sdk_infer/src/tcb705_dual_sdk_infer/rtc_policy_server.py) 和 [执行桥](lz/sjn/tcb705_dual_sdk_infer/src/tcb705_dual_sdk_infer/eef_direct_bridge.py)。
3. [第四轮脚本](lz/sjn/tcb705_dual_sdk_infer/run_round4_step010000_test.sh) 绑定了特定检查点路径和文件大小。复现实验需要原始第四轮权重。启用接管前，先检查 [VR 发布器](lz/sjn/tcb705_dual_sdk_infer/run_dagger_vr_publisher.sh) 和接管配置。

## 复现范围

视频展示原机实拍结果。仓库保留多套实验脚本，部分路径依赖原机工作区。当前公开版本未在全新 GPU 环境或实体机械臂上完成端到端验证。第三方组件请参阅各子目录的许可文件。
