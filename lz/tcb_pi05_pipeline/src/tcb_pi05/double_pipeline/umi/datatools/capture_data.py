import math
import rclpy
from rclpy.node import Node
import json
import os
import argparse
import yaml
import time
import threading
import cv2
from cv_bridge import CvBridge
from rosidl_runtime_py import message_to_ordereddict
from rosidl_runtime_py.utilities import get_message
from std_msgs.msg import String
from std_srvs.srv import Trigger

_IMAGE_TYPES = {"sensor_msgs/msg/Image", "sensor_msgs/msg/CompressedImage"}
_POSE_STAMPED_TYPE = "geometry_msgs/msg/PoseStamped"
_FLOAT64_MULTI_ARRAY_TYPE = "std_msgs/msg/Float64MultiArray"
_SCALAR_DATA_TYPES = {
    "std_msgs/msg/Float32",
    "std_msgs/msg/Float64",
    "std_msgs/msg/Int16",
    "std_msgs/msg/Int32",
    "std_msgs/msg/Int64",
    "std_msgs/msg/UInt16",
    "std_msgs/msg/UInt32",
    "std_msgs/msg/UInt64",
}
_bridge = CvBridge()


def _quaternion_to_euler(x: float, y: float, z: float, w: float) -> tuple[float, float, float]:
    sinr_cosp = 2 * (w * x + y * z)
    cosr_cosp = 1 - 2 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2 * (w * y - z * x)
    pitch = math.copysign(math.pi / 2, sinp) if abs(sinp) >= 1 else math.asin(sinp)

    siny_cosp = 2 * (w * z + x * y)
    cosy_cosp = 1 - 2 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)

    return roll, pitch, yaw


def _flatten(d: dict) -> dict:
    result = {}
    for k, v in d.items():
        if isinstance(v, dict):
            result.update(_flatten(v))
        else:
            result[k] = v
    return result


def _is_pose_array_topic(topic_name: str) -> bool:
    lowered = topic_name.lower()
    return "pose" in lowered or "eef" in lowered or "tcp" in lowered


def _is_gripper_feedback_topic(topic_name: str) -> bool:
    lowered = topic_name.lower()
    return "gripper" in lowered or "current_opening" in lowered


def _pose_array_to_dict(values: list[float]) -> dict:
    data = [float(v) for v in values]
    if len(data) >= 7:
        # direct-SDK pose publishers use scipy Rotation.as_quat(): [qx, qy, qz, qw].
        x, y, z, qx, qy, qz, qw = data[:7]
        roll, pitch, yaw = _quaternion_to_euler(qx, qy, qz, qw)
        return {
            "x": x,
            "y": y,
            "z": z,
            "roll": roll,
            "pitch": pitch,
            "yaw": yaw,
            "qw": qw,
            "qx": qx,
            "qy": qy,
            "qz": qz,
            "quat_order": "xyzw",
            "data": data,
        }
    if len(data) >= 6:
        x, y, z, roll, pitch, yaw = data[:6]
        return {"x": x, "y": y, "z": z, "roll": roll, "pitch": pitch, "yaw": yaw, "data": data}
    if len(data) >= 3:
        x, y, z = data[:3]
        return {"x": x, "y": y, "z": z, "roll": 0.0, "pitch": 0.0, "yaw": 0.0, "data": data}
    return {"x": 0.0, "y": 0.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0, "data": data}


class DataCapture(Node):
    def __init__(
        self,
        topics: list[dict],
        save_path: str,
        *,
        return_home_on_stop: bool = False,
        return_home_service: str = "/tcb705_hybrid/return_home",
        return_home_status_topic: str = "/tcb705_hybrid/return_home_status",
    ):
        """
        Args:
            topics: 话题配置列表，每项包含 'name'、'type'、'sub_path'
            save_path: 数据保存根目录
        """
        super().__init__('data_capture')
        self.save_path = save_path
        self.start_time = time.time()

        # 统计数据：{topic_name: {"total": int, "last_sec": int}}
        self.stats: dict[str, dict] = {}
        self._return_home_on_stop = bool(return_home_on_stop)
        self._return_home_running = threading.Event()
        self._return_home_terminal = threading.Event()
        self._return_home_status = "idle"
        self._return_home_client = None

        for topic in topics:
            topic_dir = os.path.join(save_path, topic['sub_path'])
            os.makedirs(topic_dir, exist_ok=True)
            msg_class = get_message(topic['type'])
            self.stats[topic['name']] = {"total": 0, "last_sec": 0}
            self.create_subscription(
                msg_class,
                topic['name'],
                self._make_callback(topic['name'], topic['type'], topic_dir),
                10,
            )

        if self._return_home_on_stop:
            self._return_home_client = self.create_client(Trigger, return_home_service)
            self.create_subscription(String, return_home_status_topic, self._return_home_status_callback, 10)

        # 每秒刷新一次终端统计。
        # 注意：必须在独立线程里打印，不能用 ROS 定时器。rclpy.spin 是单线程执行器，
        # 定时器回调会和所有订阅回调抢同一个线程；清屏+flush 打印经 SSH 可阻塞上百毫秒，
        # 期间所有话题的写盘回调停摆、消息被 DDS 丢弃，导致每秒一次的同步丢帧（视频"一跳一跳"）。
        self._stats_stop = threading.Event()
        self._stats_thread = threading.Thread(target=self._stats_loop, daemon=True)
        self._stats_thread.start()

        topic_list = ', '.join(t['name'] for t in topics)
        self.get_logger().info(f'DataCapture started | topics: [{topic_list}] | save_path: {save_path}')

    def _return_home_status_callback(self, message: String) -> None:
        status = str(message.data).strip().lower()
        self._return_home_status = status
        if status == "running":
            self._return_home_running.set()
            return
        # Ignore a latched completion from a previous episode until this
        # capture has observed the new request's running transition.
        if status in ("succeeded", "failed") and self._return_home_running.is_set():
            self._return_home_terminal.set()

    def return_home_and_wait(self, timeout_sec: float) -> None:
        """Keep subscriptions active while hybrid returns both arms home."""
        if self._return_home_client is None:
            return
        timeout_sec = max(1.0, float(timeout_sec))
        if not self._return_home_client.wait_for_service(timeout_sec=5.0):
            raise RuntimeError('hybrid return-home service is unavailable')
        self._return_home_running.clear()
        self._return_home_terminal.clear()
        self._return_home_status = "requesting"
        future = self._return_home_client.call_async(Trigger.Request())
        deadline = time.monotonic() + timeout_sec
        while not future.done() and time.monotonic() < deadline:
            time.sleep(0.02)
        if not future.done():
            raise RuntimeError('timed out waiting for hybrid return-home service response')
        response = future.result()
        if not response.success:
            raise RuntimeError(f'hybrid rejected return-home: {response.message}')
        self.get_logger().info('Return-home accepted; continuing capture until both arms reach home.')
        while time.monotonic() < deadline:
            if self._return_home_terminal.wait(timeout=0.1):
                if self._return_home_status == "succeeded":
                    self.get_logger().info('Return-home completed; stopping capture.')
                    return
                raise RuntimeError('hybrid return-home failed; capture is kept fail-closed')
        raise RuntimeError(f'timed out waiting for return-home completion after {timeout_sec:g}s')

    def _make_callback(self, topic_name: str, msg_type: str, topic_dir: str):
        is_image = msg_type in _IMAGE_TYPES
        is_pose = msg_type == _POSE_STAMPED_TYPE
        is_pose_array = msg_type == _FLOAT64_MULTI_ARRAY_TYPE and _is_pose_array_topic(topic_name)
        is_gripper_scalar = msg_type in _SCALAR_DATA_TYPES and _is_gripper_feedback_topic(topic_name)

        def callback(msg):
            if hasattr(msg, 'header'):
                sec = msg.header.stamp.sec
                nanosec = msg.header.stamp.nanosec
            else:
                stamp = self.get_clock().now().to_msg()
                sec = stamp.sec
                nanosec = stamp.nanosec

            timestamp_str = f"{sec}.{nanosec // 1000:06d}"
            try:
                if is_image:
                    img = _bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
                    file_name = os.path.join(topic_dir, f"{timestamp_str}.jpg")
                    cv2.imwrite(file_name, img, [cv2.IMWRITE_JPEG_QUALITY, 100])
                elif is_pose:
                    p = msg.pose.position
                    o = msg.pose.orientation
                    roll, pitch, yaw = _quaternion_to_euler(o.x, o.y, o.z, o.w)
                    data_to_save = {"x": p.x, "y": p.y, "z": p.z,
                                    "roll": roll, "pitch": pitch, "yaw": yaw}
                    file_name = os.path.join(topic_dir, f"{timestamp_str}.json")
                    with open(file_name, 'w') as f:
                        json.dump(data_to_save, f, separators=(',', ':'))
                elif is_pose_array:
                    data_to_save = _pose_array_to_dict(list(msg.data))
                    file_name = os.path.join(topic_dir, f"{timestamp_str}.json")
                    with open(file_name, 'w') as f:
                        json.dump(data_to_save, f, separators=(',', ':'))
                elif is_gripper_scalar:
                    value = float(msg.data)
                    data_to_save = {"angle": value, "data": value}
                    file_name = os.path.join(topic_dir, f"{timestamp_str}.json")
                    with open(file_name, 'w') as f:
                        json.dump(data_to_save, f, separators=(',', ':'))
                else:
                    raw = message_to_ordereddict(msg)
                    raw.pop('header', None)
                    data_to_save = _flatten(raw)
                    file_name = os.path.join(topic_dir, f"{timestamp_str}.json")
                    with open(file_name, 'w') as f:
                        json.dump(data_to_save, f, separators=(',', ':'))
                self.stats[topic_name]["total"] += 1
                self.stats[topic_name]["last_sec"] += 1
            except Exception as e:
                self.get_logger().error(f'Failed to save [{topic_name}]: {e}')
        return callback

    def _stats_loop(self):
        # 在独立线程中定时打印统计，避免阻塞 ROS 执行器线程（见 __init__ 中的说明）。
        while not self._stats_stop.wait(1.0):
            try:
                self._print_stats()
            except Exception:
                pass

    def _print_stats(self):
        elapsed = time.time() - self.start_time
        h = int(elapsed // 3600)
        m = int((elapsed % 3600) // 60)
        s = int(elapsed % 60)

        lines = [
            f"\033[2J\033[H",  # 清屏并回到顶部
            f"  采集时长: {h:02d}:{m:02d}:{s:02d}",
            f"  {'话题':<40} {'本秒':>6}  {'累计':>8}  {'频率':>8}",
            f"  {'-' * 68}",
        ]
        for topic_name, stat in self.stats.items():
            total = stat["total"]
            last_sec = stat["last_sec"]
            freq = total / elapsed if elapsed > 0 else 0.0
            lines.append(f"  {topic_name:<40} {last_sec:>6}  {total:>8}  {freq:>7.2f} Hz")
            stat["last_sec"] = 0  # 重置本秒计数

        print("\n".join(lines), flush=True)


def load_config(config_path: str) -> dict:
    with open(config_path, 'r') as f:
        cfg = yaml.safe_load(f)
    if 'topics' not in cfg:
        raise ValueError("配置文件必须包含 'topics' 字段")
    for t in cfg['topics']:
        if 'name' not in t or 'type' not in t or 'sub_path' not in t:
            raise ValueError(f"每个 topic 条目必须包含 'name'、'type'、'sub_path' 字段，错误条目: {t}")
    return cfg


def main():
    parser = argparse.ArgumentParser(
        description='独立捕获多个 ROS2 话题数据并分别保存为 JSON',
        formatter_class=argparse.RawTextHelpFormatter,
        epilog=(
            "示例:\n"
            "  python capture_datapy \\\n"
            "    datasetDir:=$MY_FOLDER_PATH episodeIndex:=$file_id\n"
        )
    )
    default_config = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'capture_config.yaml')
    parser.add_argument('--config', default=default_config, metavar='CONFIG.yaml',
                        help=f'YAML 配置文件路径（默认: {default_config}）')
    parser.add_argument('--dataset-dir', required=True, metavar='PATH', help='主文件夹路径')
    parser.add_argument('--episode-index', required=True, metavar='NAME', help='当前子集路径')
    parser.add_argument('--return-home-on-stop', action='store_true',
                        help='按回车后请求 hybrid 回原点；采集保持运行直到回原完成')
    parser.add_argument('--return-home-service', default='/tcb705_hybrid/return_home')
    parser.add_argument('--return-home-status-topic', default='/tcb705_hybrid/return_home_status')
    parser.add_argument('--return-home-timeout-sec', type=float, default=60.0)
    parsed, ros_args = parser.parse_known_args()

    cfg = load_config(parsed.config)
    save_path = os.path.join(parsed.dataset_dir, f'episode{parsed.episode_index}')

    rclpy.init(args=ros_args if ros_args else None)
    node = DataCapture(
        cfg['topics'],
        save_path,
        return_home_on_stop=parsed.return_home_on_stop,
        return_home_service=parsed.return_home_service,
        return_home_status_topic=parsed.return_home_status_topic,
    )

    spin_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin_thread.start()

    try:
        input("按回车键后双臂回原点；回原过程继续采集，完成后停止...\n" if parsed.return_home_on_stop else "按回车键停止采集...\n")
        if parsed.return_home_on_stop:
            node.return_home_and_wait(parsed.return_home_timeout_sec)
    except KeyboardInterrupt:
        pass
    finally:
        node._stats_stop.set()
        node.destroy_node()
        rclpy.shutdown()
        spin_thread.join(timeout=2.0)


if __name__ == '__main__':
    main()
