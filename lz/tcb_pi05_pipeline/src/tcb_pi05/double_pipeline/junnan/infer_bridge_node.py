#!/usr/bin/env python3
"""
infer_bridge_node.py  (运行于系统 Python 3.10 + ROS 2 Humble)

职责 (RTC / Real-Time Chunking 异步推理版):
1. 处理所有 rclpy I/O: 订阅相机 + 8D 状态; 发布单点动作到 /arm_trajectory。
2. 退化为「15Hz 拉取-执行代理」: 每 tick 把最新观测发给 policy_server (= notify_observation),
   收回 policy_server 从其 ActionQueue 弹出的「下一个待执行单步动作」(= get_action), 发布出去。
3. 推理与执行的重叠、RTC 衔接、inference_delay 自动测量, 全部在 policy_server 内部完成;
   bridge 不再持有令牌、不再等 /chunk_done、不再按 chunk 分块。

节拍说明:
- bridge 以固定 FPS 从 server 拉取并发布单点动作; arm 节点须以相近速率单点连续执行。
- server ActionQueue 的消费索引 (执行进度) 由本节点的拉取节拍推进, 因此每次拉到的动作
  都应当被 arm 节点真实执行 (不要丢弃)。

这样 rclpy(3.10) 与 lerobot(3.12) 分处两个进程, 互不污染。

依赖: 在 ROS 环境里 `pip install pyzmq` (cv2 由 cv_bridge 提供)。
"""

import time
import pickle
import threading

import cv2
import numpy as np
import zmq
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray, Float64MultiArray
from sensor_msgs.msg import Image
from cv_bridge import CvBridge

# 必须与数据转换脚本 (TARGET_W, TARGET_H) 完全一致
TARGET_W, TARGET_H = 224, 224

# 本地通信地址 (与 policy_server 一致)
ZMQ_ADDR = "tcp://127.0.0.1:5555"
# 推理回复超时 (ms): server 端只做「更新观测 + 弹出单步」, 应当很快; 超时则重建 socket。
ZMQ_RECV_TIMEOUT_MS = 2000

TASK_INSTRUCTION = "Take the item from the table and place it in the basket"

# 控制频率 (Hz): 必须与训练数据帧率 / policy_server 的 FPS 一致。
FPS = 15.0

# 摄像头话题 -> 模型输入特征键名 (须与训练数据特征名逐字一致)
CAMERA_MAPPING = {
    '/camera_fisheye/color/image_raw': 'observation.images.pika_fish_l',
    '/camera/color/image_raw':         'observation.images.pika_depth_l',
}


# ── 版本无关的 numpy 编解码 ──
def _enc(a):
    a = np.ascontiguousarray(a)
    return {"b": a.tobytes(), "d": str(a.dtype), "s": tuple(a.shape)}


def _dec(t):
    return np.frombuffer(t["b"], dtype=np.dtype(t["d"])).reshape(t["s"]).copy()


class InferBridgeNode(Node):
    def __init__(self):
        super().__init__('infer_bridge_node')
        self.bridge = CvBridge()

        # 数据缓存
        self.latest_state_8d = None
        self.latest_images = {key: None for key in CAMERA_MAPPING.values()}
        self._data_lock = threading.Lock()

        self.ctx = zmq.Context()

        # ── ROS 订阅 ──
        self.create_subscription(Float32MultiArray, '/model/observation_state', self.state_cb, 10)
        for topic, feature_key in CAMERA_MAPPING.items():
            self.create_subscription(
                Image, topic,
                lambda msg, k=feature_key: self.image_cb(msg, k),
                10,
            )

        # ── ROS 发布 (单点动作: 8 floats) ──
        self.action_pub = self.create_publisher(Float64MultiArray, '/arm_trajectory', 10)

        # ── 拉取-执行工作线程 (固定 FPS) ──
        self._shutdown = threading.Event()
        threading.Thread(target=self._pull_loop, daemon=True).start()

        self.get_logger().info(f"推理桥 (RTC 代理) 已启动, 以 {FPS}Hz 拉取单步动作, 等待话题数据接入...")

    # ─────────────────────────── 回调 ───────────────────────────
    def state_cb(self, msg: Float32MultiArray):
        with self._data_lock:
            self.latest_state_8d = np.array(msg.data, dtype=np.float32)

    def image_cb(self, msg: Image, feature_key: str):
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, "rgb8")
            cv_image = cv2.resize(cv_image, (TARGET_W, TARGET_H), interpolation=cv2.INTER_AREA)
            with self._data_lock:
                self.latest_images[feature_key] = cv_image
        except Exception as e:
            self.get_logger().error(f"图像转换失败 ({feature_key}): {e}")

    # ────────────────────── ZMQ ──────────────────────
    def _make_socket(self):
        sock = self.ctx.socket(zmq.REQ)
        sock.setsockopt(zmq.LINGER, 0)
        sock.setsockopt(zmq.RCVTIMEO, ZMQ_RECV_TIMEOUT_MS)
        sock.connect(ZMQ_ADDR)
        return sock

    def _snapshot_obs(self):
        """拷贝当前最新观测; 数据未就绪返回 None。"""
        with self._data_lock:
            if self.latest_state_8d is None:
                return None
            if any(img is None for img in self.latest_images.values()):
                return None
            state = self.latest_state_8d.copy()
            images = {k: v.copy() for k, v in self.latest_images.items()}
        return {
            "task": TASK_INSTRUCTION,
            "state": _enc(state),
            "images": {k: _enc(v) for k, v in images.items()},
        }

    # ────────────────────── 拉取-执行循环 ──────────────────────
    def _pull_loop(self):
        sock = self._make_socket()
        period = 1.0 / FPS
        next_t = time.perf_counter()
        logged_ready = False

        while rclpy.ok() and not self._shutdown.is_set():
            # 固定节拍
            next_t += period
            sleep_t = next_t - time.perf_counter()
            if sleep_t > 0:
                time.sleep(sleep_t)
            else:
                next_t = time.perf_counter()  # 落后则重置节拍, 避免追赶式爆发

            obs = self._snapshot_obs()
            if obs is None:
                continue

            try:
                sock.send(pickle.dumps(obs))
                rep = pickle.loads(sock.recv())
            except Exception as e:
                self.get_logger().error(f"与策略服务通信失败: {e}, 重建连接")
                sock.close(0)
                sock = self._make_socket()
                continue

            if not rep.get("ok"):
                self.get_logger().error(f"策略服务返回错误: {rep.get('error')}")
                continue

            action = rep.get("action")
            if action is None:
                # 队列尚未填充 (首次推理进行中) 或暂时见底, 等下一拍
                continue

            if not logged_ready:
                self.get_logger().info("已开始执行 RTC 动作流")
                logged_ready = True

            a = _dec(action)  # [8]
            out_msg = Float64MultiArray()
            out_msg.data = a.astype(np.float64).tolist()  # 8 floats (单点)
            self.action_pub.publish(out_msg)

    def destroy_node(self):
        self._shutdown.set()
        try:
            self.ctx.term()
        except Exception:
            pass
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = InferBridgeNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("收到终止信号, 关闭推理桥...")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
