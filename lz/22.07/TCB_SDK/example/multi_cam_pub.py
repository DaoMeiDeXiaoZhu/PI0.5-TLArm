#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
import threading

class CameraPublisher:
    """独立的摄像头抓取与发布类"""
    def __init__(self, node, device_path, width, height, fps, topic_name):
        self.node = node
        self.device_path = device_path
        self.topic_name = topic_name
        
        # 创建 ROS 2 发布者
        self.publisher = self.node.create_publisher(Image, topic_name, 10)
        self.bridge = CvBridge()
        
        # 初始化 OpenCV
        self.cap = cv2.VideoCapture(device_path)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        # 强制指定为 MJPG 格式（解决 99% 的 UVC 摄像头色彩发青/发蓝问题）
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        
        if not self.cap.isOpened():
            self.node.get_logger().error(f'无法打开摄像头设备: {device_path}')
            self.is_running = False
        else:
            self.node.get_logger().info(f'成功打开 {device_path}，准备发布至 {topic_name}')
            self.is_running = True
            
            # 开启独立线程循环读取画面（防止高低帧率互相阻塞）
            self.thread = threading.Thread(target=self.capture_loop)
            self.thread.start()

    def capture_loop(self):
        while self.is_running and rclpy.ok():
            ret, frame = self.cap.read()
            if ret:
                msg = self.bridge.cv2_to_imgmsg(frame, encoding="bgr8")
                msg.header.stamp = self.node.get_clock().now().to_msg()
                msg.header.frame_id = f"{self.topic_name.strip('/')}_frame"
                self.publisher.publish(msg)
            else:
                self.node.get_logger().warn(f'从 {self.device_path} 读取画面失败', throttle_duration_sec=2.0)

    def stop(self):
        self.is_running = False
        if hasattr(self, 'thread'):
            self.thread.join()
        self.cap.release()
        self.node.get_logger().info(f'{self.device_path} 资源已释放')

class MultiCameraNode(Node):
    def __init__(self):
        super().__init__('multi_camera_node')
        
        # 初始化 video2 (1920x1200 @ 5FPS)
        self.cam2 = CameraPublisher(
            node=self, 
            device_path='/dev/video2', 
            width=640, height=480, fps=30, 
            topic_name='/camera2/image_raw'
        )
        
        # 初始化 video6 (256x144 @ 90FPS)
        self.cam6 = CameraPublisher(
            node=self, 
            device_path='/dev/video6', 
            width=640, height=480, fps=30, 
            topic_name='/camera6/image_raw'
        )

    def shutdown(self):
        self.cam2.stop()
        self.cam6.stop()

def main(args=None):
    rclpy.init(args=args)
    node = MultiCameraNode()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info('收到停止信号，正在关闭...')
    finally:
        node.shutdown()
        rclpy.shutdown()

if __name__ == '__main__':
    main()