#!/bin/bash

SESSION_TAG="PIKA_LAUNCH_$(date +%s)"

cleanup() {
    echo -e "\n正在彻底清理所有子进程..."
    pkill -f "$SESSION_TAG"
    exit
}

trap cleanup SIGINT SIGTERM SIGHUP EXIT

echo "正在启动子系统 (多标签模式)..."

gnome-terminal --tab --title="Sensor" -- bash -c "export SESSION_MARK=$SESSION_TAG; bash ~/pika_ros/scripts/start_single_gripper.bash; exec bash" &

sleep 0.2

gnome-terminal --tab --title="SpaceMouse" -- bash -c "export SESSION_MARK=$SESSION_TAG; bash ~/spacemouse_ros2_1/spacemouse_ros2/start_spacemouse_teleop_stack.sh; exec bash" &

sleep 0.2

gnome-terminal --tab --title="Gripper" -- bash -c "export SESSION_MARK=$SESSION_TAG; python3 ~/spacemouse_ros2_1/spacemouse_ros2/ctrl_gripper.py; exec bash" &

echo "所有标签页已在同一窗口启动。"

while true; do
    sleep 1
done
