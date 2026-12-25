#!/usr/bin/env python3
"""
trajectory_publisher_test.py

从 HDF5 文件读取 eef_pose 数据，以闭环阻塞(Chunk-by-Chunk)方式持续发布 10 点轨迹。
等待下位机反馈 /chunk_done 信号后，再发布下一个 Chunk。
用于测试端到端 VLM 模型的执行逻辑。
"""
import os
import sys

import h5py
import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray, Bool

DEFAULT_HDF5  = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data.hdf5')
DATASET_NAME  = 'eef_pose'
WINDOW_SIZE   = 10   
DIM_PER_POINT = 14
DONE_TOPIC    = '/chunk_done'


class TrajectoryPublisher(Node):

    def __init__(self):
        super().__init__('trajectory_publisher_test')

        # ── ROS 参数 ─────────────────────────────────────────────────
        self.declare_parameter('hdf5_path',  DEFAULT_HDF5)
        self.declare_parameter('step',       WINDOW_SIZE)  # 每次前进帧数=窗口大小，保证无重叠
        self.declare_parameter('loop',       True)         # 到末尾后是否循环

        hdf5_path  = self.get_parameter('hdf5_path').value
        self.step  = self.get_parameter('step').value
        self.loop  = self.get_parameter('loop').value

        # ── 加载数据 ─────────────────────────────────────────────────
        self.data = self._load_hdf5(hdf5_path)   
        self.total = len(self.data)
        self.idx = 0   

        # ── ROS 通信 ─────────────────────────────────────────────────
        # 发送轨迹
        self.pub = self.create_publisher(Float64MultiArray, '/arm_trajectory', 10)
        # 接收完成信号
        self.sub = self.create_subscription(Bool, DONE_TOPIC, self._done_callback, 10)

        self.get_logger().info(
            f'已加载 {self.total} 帧，窗口={WINDOW_SIZE}，步长={self.step}，循环={self.loop}'
        )
        self.get_logger().info('等待 2.0 秒，让机械臂节点完成初始化与锚定...')

        # ── 启动器（仅执行一次，用于发射第一个 Chunk 启动闭环）─────────
        self.kickoff_timer = self.create_timer(2.0, self._kickoff)

    # ──────────────────────────────────────────────────────────────────
    def _load_hdf5(self, path: str) -> np.ndarray:
        if not os.path.exists(path):
            self.get_logger().fatal(f'HDF5 文件不存在: {path}')
            raise FileNotFoundError(path)

        with h5py.File(path, 'r') as f:
            if DATASET_NAME not in f:
                available = list(f.keys())
                self.get_logger().fatal(f'数据集 "{DATASET_NAME}" 不存在，可用: {available}')
                raise KeyError(DATASET_NAME)
            data = np.array(f[DATASET_NAME], dtype=np.float64)

        if data.ndim != 2 or data.shape[1] != DIM_PER_POINT:
            self.get_logger().fatal(f'数据形状异常: {data.shape}，期望 (N, {DIM_PER_POINT})')
            raise ValueError(f'bad shape {data.shape}')

        return data

    # ──────────────────────────────────────────────────────────────────
    def _kickoff(self):
        """发射第一个 Chunk 启动闭环"""
        self.kickoff_timer.cancel() # 取消定时器，保证只触发一次
        self.get_logger().info('>>> 发送首个 Chunk 启动工作流 <<<')
        self._publish_next_chunk()

    def _done_callback(self, msg: Bool):
        """收到机械臂的完成信号"""
        if msg.data:
            self.get_logger().info('✅ 收到 /chunk_done 信号，模拟[拍图->推理]耗时，准备发送下一个 Chunk...')
            # 如果想模拟模型推理的耗时，可以在这里加一点 sleep (例如 time.sleep(0.5))
            self._publish_next_chunk()

    def _publish_next_chunk(self):
        """核心发送逻辑"""
        # 边界检查
        if self.idx + WINDOW_SIZE > self.total:
            if self.loop:
                self.idx = 0
                self.get_logger().info('🔁 数据播放完毕，循环重置')
            else:
                self.get_logger().info('🛑 数据播放完毕，停止发布')
                return

        # 截取当前 Chunk
        window = self.data[self.idx : self.idx + WINDOW_SIZE]

        msg = Float64MultiArray()
        msg.data = window.flatten().tolist()
        self.pub.publish(msg)

        self.get_logger().info(
            f'已发布窗口 [{self.idx}, {self.idx + WINDOW_SIZE}) | '
            f'当前等待机械臂执行完成...'
        )

        # 步进索引，为下一次做准备
        self.idx += self.step


def main(args=None):
    rclpy.init(args=args)
    node = TrajectoryPublisher()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info('收到停止信号')
    finally:
        rclpy.shutdown()


if __name__ == '__main__':
    main()