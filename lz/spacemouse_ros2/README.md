# `spacemouse_ros2`

一个独立的 ROS 2 Python 包（在 Humble、Jazzy 等常见发行版下可用），用来读取 SpaceMouse 并发布两类话题：

- 原始输入：`sensor_msgs/msg/Joy`
- 处理后的 6DoF 速度：`geometry_msgs/msg/TwistStamped`

## 目录

- `package.xml`
- `setup.py`
- `spacemouse_ros2/spacemouse_input.py`
- `spacemouse_ros2/spacemouse_node.py`
- `udev/99-spacemouse-3dconnexion-hidraw.rules`（Linux HID 权限，见下文）

## 依赖

`backend` 为 `hid` 或 `auto` 走 HID 时，需要 PyPI 包 **`hidapi`**（Linux 上本节点优先用其 **`hidraw`** 后端走 `/dev/hidraw*`，避免默认 **`hid`**（libusb）在设备已被内核占用时出现 `open failed`）。`ros2 run` 使用的解释器一般是 **`/usr/bin/python3`**（与当前 shell 里的 conda 无关）。

- **推荐（Ubuntu / Debian，需管理员）**：`sudo apt install python3-hidapi`
- **否则**：对系统 Python 安装 PyPI 包，例如  
  `python3 -m pip install --user hidapi --break-system-packages`  
  （若未加 `--break-system-packages` 且系统启用了 PEP 668，pip 会拒绝写入。）

若已解决 `ModuleNotFoundError: No module named 'hid'`，但仍报 **`Unable to open supported SpaceMouse HID device` / `open failed`**，说明枚举到了设备但 **`/dev/hidraw*` 对当前用户不可读**（常见为 `crw------- root root`）。

1. 确认用户在 **`plugdev`** 组：`groups` 里应有 `plugdev`；没有则执行 `sudo usermod -aG plugdev "$USER"` 后 **重新登录**。
2. 安装本仓库提供的 udev 规则（VID `256f` 为 3Dconnexion）：

```bash
cd /path/to/spacemouse_ros2
sudo cp udev/99-spacemouse-3dconnexion-hidraw.rules /etc/udev/rules.d/
sudo udevadm control --reload-rules && sudo udevadm trigger
```

3. **拔掉 SpaceMouse 再插上**（或重启），再检查：  
   `ls -l /dev/hidraw*` 中对应节点应为 **`root plugdev` 且 `crw-rw----`**。

仅用于本地调试时，可临时：`sudo chmod 666 /dev/hidrawN`（**N** 用 `udevadm info` 对照 `256f` 设备，不推荐长期使用）。

## 话题

- `/spacemouse/raw`
  - 类型：`sensor_msgs/msg/Joy`
  - `axes = [tx, ty, tz, rx, ry, rz]`
  - `buttons = [left, right]`

- `/spacemouse/twist`
  - 类型：`geometry_msgs/msg/TwistStamped`
  - `linear = decouple(shape(deadzone(translation), pos_expo) * pos_scale, angular)`
  - `angular = shape(deadzone(rotation), rot_expo) * rot_scale`

## 参数

- `backend`: `auto` / `hid` / `js`
- `device_name`: 可选，精确 HID 产品名
- `frame_id`: 默认 `spacemouse`
- `deadzone`: 默认 `0.02`
- `pos_scale`: 默认 `0.3`
- `pos_expo`: 默认 `2.5`
- `rot_scale`: 默认 `0.9`
- `rot_expo`: 默认 `2.5`
- `rot_dominance_ratio`: 默认 `1.5`
- `rot_translation_keep`: 默认 `0.05`
- `disable_rot_translation_decouple`: 默认 `false`
- `poll_hz`: 默认 `250.0`
- `publish_hz`: 默认 `100.0`
- `joy_topic`: 默认 `/spacemouse/raw`
- `twist_topic`: 默认 `/spacemouse/twist`

## 构建

先 `source` 本机已安装的 ROS 2（`/opt/ros` 下目录名须一致，例如 **jazzy**、**humble**）：

```bash
source /opt/ros/jazzy/setup.bash   # 若安装的是 Humble，则改为 humble
colcon build --base-paths /path/to/spacemouse_ros2 --symlink-install --merge-install --install-base /path/to/spacemouse_ros2/.install
```

若在仓库上级目录执行 `colcon build`，`build/` 会落在当前目录；`--install-base` 指向包内 `.install` 是允许的。

若构建报错 `File exists` 且指向 `.install` 下的 symlink，多半是此前安装目录损坏，可先删掉再编：

```bash
rm -rf /path/to/spacemouse_ros2/.install /path/to/工作区/build/spacemouse_ros2
```

## 运行

```bash
source /opt/ros/jazzy/setup.bash   # 与构建时同一发行版
source /path/to/spacemouse_ros2/.install/setup.bash
ros2 run spacemouse_ros2 spacemouse_node --ros-args -p backend:=hid
```

若要显式与 MuJoCo 默认手感一致，可指定：

```bash
ros2 run spacemouse_ros2 spacemouse_node --ros-args -p backend:=hid -p deadzone:=0.02 -p pos_scale:=0.3 -p pos_expo:=2.5 -p rot_expo:=2.5
```

## 查看输出

```bash
ros2 topic echo /spacemouse/raw
ros2 topic echo /spacemouse/twist
```
