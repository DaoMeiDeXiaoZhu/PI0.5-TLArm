# 离线轨迹数据检查

`offline_hdf5_trajectory_replay.py` 只读取原始 UMI `data.hdf5`，把三路录制视频和双臂记录的末端轨迹合成为一个 MP4。它不导入 ROS、不连接 SDK、不发布话题，因此不会让真机运动。

## 现在即可使用：三相机视频 + 轨迹面板

```bash
cd /home/ubuntu/lz
/home/ubuntu/miniconda3/envs/tl_lerobot/bin/python sjn/offline_hdf5_trajectory_replay.py \
  --hdf5 tcb_pi05_pipeline/src/tcb_pi05/double_pipeline/umi/pika_data/0-26-07-22/episode0/data.hdf5 \
  --output sjn/output/episode0_offline_check.mp4
```

输出固定为 1280x720：左边是中心相机，右边依次为左腕、右腕和轨迹 XY 面板。轨迹面板的实线是当前帧以前的记录轨迹，绿色虚线是后续记录轨迹。没有相机标定时，左右臂轨迹分别显示在各自机械臂 base 坐标的 XY 平面，不能错误地假装叠加到中心相机像素。

常用截取示例：

```bash
/home/ubuntu/miniconda3/envs/tl_lerobot/bin/python sjn/offline_hdf5_trajectory_replay.py \
  --hdf5 tcb_pi05_pipeline/src/tcb_pi05/double_pipeline/umi/pika_data/0-26-07-22/episode0/data.hdf5 \
  --output sjn/output/episode0_frames300_600.mp4 \
  --start-frame 300 --max-frames 300
```

## 把轨迹画到中心相机画面

需要一次真实的中心相机标定，且相机/双臂底座在历史采集后没有移动。复制 `global_camera_calibration.example.json`，填写真实数值，然后运行：

```bash
cp sjn/global_camera_calibration.example.json sjn/global_camera_calibration.json

/home/ubuntu/miniconda3/envs/tl_lerobot/bin/python sjn/offline_hdf5_trajectory_replay.py \
  --hdf5 tcb_pi05_pipeline/src/tcb_pi05/double_pipeline/umi/pika_data/0-26-07-22/episode0/data.hdf5 \
  --output sjn/output/episode0_global_overlay.mp4 \
  --calibration sjn/global_camera_calibration.json
```

配置可由下面的实时采集标定脚本自动生成；不需要手填 4x4 矩阵。

```bash
source /opt/ros/jazzy/setup.bash
/usr/bin/python3 sjn/live_global_camera_extrinsic_calibration.py
```

它只订阅中心相机图像、`CameraInfo`、左右 `/tlibot_vr_direct_sdk/arm_pose_*`，不会控制机械臂。请在每个夹爪上贴一个开合不移动的可见小标记（色点或 ArUco），每次都点击同一标记中心，再按 `l` 保存左臂或按 `r` 保存右臂。脚本会同时估计这个标记相对 `link_end` TCP 的固定偏移，因此不需要猜不可见的 TCP 在夹爪上的位置。每侧采集 15--25 个覆盖桌面不同 X/Y/Z、且包含若干不同末端朝向的点；按 `s` 后会输出 `sjn/global_camera_extrinsics.json`，可直接传给离线回放器：

```bash
/usr/bin/python3 sjn/offline_hdf5_trajectory_replay.py \
  --hdf5 tcb_pi05_pipeline/src/tcb_pi05/double_pipeline/umi/pika_data/0-26-07-22/episode0/data.hdf5 \
  --output sjn/output/episode0_global_overlay.mp4 \
  --calibration sjn/global_camera_extrinsics.json
```

默认 `--projection-point auto` 会把轨迹画在实时标定时点击的可见标记点；这最适合视觉检查。使用 `--projection-point tcp` 可改为画原始数据里的 `link_end` TCP（它可能在夹爪结构内部、不可见）。

**先做实时复核，再看历史视频。** 以已有标定启动同一个工具：

```bash
source /opt/ros/jazzy/setup.bash
/usr/bin/python3 sjn/live_global_camera_extrinsic_calibration.py \
  --calibration sjn/global_camera_extrinsics.json
```

窗口会持续画左红、右蓝十字圆圈；它们必须盖住你标定时点击的两个真实夹爪标记。若这里不重合，标定或坐标转换有问题；若这里重合但 7 月 22 日的旧 episode 不重合，则旧数据采集后中心相机或机械臂底座相对位置变过，或者旧记录的 `eef_pose` 语义不同。此时不能拿当前外参硬叠到旧视频上，需要用采集当时的外参，或录一段带标记的新 episode 做对应验证。

### 旧 episode 点不在夹爪上：直接用旧视频标定

历史视频没有在采集时保存外参时，使用下面的纯离线工具。它不需要真机、ROS 或遥操：在录制的中心画面上，每隔若干帧点击左右夹爪上**同一个刚性位置**（例如夹爪固定安装板中心，不能选会随开合移动的手指尖），按 `l` 或 `r` 保存。每臂选 15--25 个、位置和末端朝向差异明显的帧；按 `s` 会生成仅适用于这一套相机/底座布置的历史外参。

```bash
cd /home/ubuntu/lz
/home/ubuntu/miniconda3/envs/tl_lerobot/bin/python sjn/calibrate_hdf5_global_overlay.py \
  --hdf5 tcb_pi05_pipeline/src/tcb_pi05/double_pipeline/umi/pika_data/0-26-07-22/episode7/data.hdf5 \
  --intrinsics sjn/global_camera_extrinsics.json \
  --prior-calibration sjn/global_camera_extrinsics.json \
  --output sjn/output/episode7_historical_extrinsics.json

/home/ubuntu/miniconda3/envs/tl_lerobot/bin/python sjn/offline_hdf5_trajectory_replay.py \
  --hdf5 tcb_pi05_pipeline/src/tcb_pi05/double_pipeline/umi/pika_data/0-26-07-22/episode7/data.hdf5 \
  --output sjn/output/episode7_historical_overlay.mp4 \
  --calibration sjn/output/episode7_historical_extrinsics.json
```

带 `--prior-calibration` 时会从刚才的实时标定开始做小范围自动微调，每臂点 5--8 个即可；不带它才需要 15--25 个点做完整重标定。按键：鼠标点击选点；`l`/`r` 保存左/右臂；`[`/`]` 前后跳 30 帧；`,`/`.` 前后走 1 帧；`u` 删除最后一个点；`s` 拟合保存。生成的标定会把轨迹画回你所点击的刚性夹爪位置；不要混用于相机或底座位置不同的其他日期 episode。

配置含义：

- `camera_matrix`、`distortion_coefficients`：`/global_camera/color/camera_info` 的相机内参和畸变参数，必须对应 640x480 彩色画面。
- `camera_from_left_base`、`camera_from_right_base`：实时 PnP 标定得到的左右机械臂 base 坐标到中心相机 optical frame 的 4x4 齐次变换。

没有这些真实数值时，示例文件不能用于渲染；其中的单位矩阵只是 JSON 格式模板。标定成功后，中心画面会显示左臂红色、右臂蓝色的历史实线，以及绿色虚线的真实未来轨迹和当前末端点。

腕部相机是随末端运动的，后续需要分别完成 left/right hand-eye 标定，不能拿中心相机外参直接投影。
