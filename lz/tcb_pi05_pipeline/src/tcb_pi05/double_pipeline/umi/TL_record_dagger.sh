#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATATOOLS_DIR="${SCRIPT_DIR}/datatools"
ROS_DISTRO="${ROS_DISTRO:-jazzy}"
ROS_PYTHON_BIN="${DATATOOLS_ROS_PYTHON:-/usr/bin/python3}"
HDF5_PYTHON_BIN="${DATATOOLS_HDF5_PYTHON:-/home/ubuntu/miniconda3/envs/tl_lerobot/bin/python}"
DATA_PATH="${TCB705_UMI_DATA_PATH:-${SCRIPT_DIR}/pika_data}"
CAPTURE_CONFIG="${TCB705_CAPTURE_CONFIG:-${DATATOOLS_DIR}/capture_config_VR.yaml}"
MODE="${1:-double}"
CAMERA_PRESET="${CAMERA_PRESET:-three_camera}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib}"
RECORDING_GATE_TOPIC="${TCB705_RECORDING_GATE_TOPIC:-/tcb705_hybrid/recording_active}"
RECORDING_GATE_HZ="${TCB705_RECORDING_GATE_HZ:-5}"
RETURN_HOME_ON_STOP="${TCB705_RETURN_HOME_ON_STOP:-true}"
RETURN_HOME_SERVICE="${TCB705_RETURN_HOME_SERVICE:-/tcb705_hybrid/return_home}"
RETURN_HOME_STATUS_TOPIC="${TCB705_RETURN_HOME_STATUS_TOPIC:-/tcb705_hybrid/return_home_status}"
RETURN_HOME_TIMEOUT_SEC="${TCB705_RETURN_HOME_TIMEOUT_SEC:-60}"
RECORDING_GATE_PID=""

set +u
source "/opt/ros/${ROS_DISTRO}/setup.bash"
set -u

set_recording_gate() {
    local active="$1"
    if [[ -n "${RECORDING_GATE_PID}" ]] && kill -0 "${RECORDING_GATE_PID}" 2>/dev/null; then
        kill "${RECORDING_GATE_PID}" 2>/dev/null || true
        wait "${RECORDING_GATE_PID}" 2>/dev/null || true
    fi
    ros2 topic pub \
        --qos-reliability reliable \
        --qos-durability transient_local \
        --rate "${RECORDING_GATE_HZ}" \
        "${RECORDING_GATE_TOPIC}" std_msgs/msg/Bool "{data: ${active}}" \
        >/tmp/tcb705-recording-gate.log 2>&1 &
    RECORDING_GATE_PID=$!
    echo "[recording gate] capture_active=${active} topic=${RECORDING_GATE_TOPIC}"
}

stop_recording_gate() {
    if [[ -n "${RECORDING_GATE_PID}" ]] && kill -0 "${RECORDING_GATE_PID}" 2>/dev/null; then
        kill "${RECORDING_GATE_PID}" 2>/dev/null || true
        wait "${RECORDING_GATE_PID}" 2>/dev/null || true
    fi
    RECORDING_GATE_PID=""
}

on_exit() {
    stop_recording_gate
    # Send an explicit final pause; the hybrid bridge also fails closed after
    # its heartbeat timeout if this one-shot message cannot be delivered.
    timeout 2s ros2 topic pub --once \
        --qos-reliability reliable \
        --qos-durability transient_local \
        "${RECORDING_GATE_TOPIC}" std_msgs/msg/Bool "{data: false}" \
        >/tmp/tcb705-recording-gate.log 2>&1 || true
}

trap on_exit EXIT INT TERM
set_recording_gate false

if [ "${MODE}" == "single" ]; then
    HDF5_SCRIPT="data_to_hdf5_single.py"
    echo "当前模式：单臂 (single)"
elif [ "${MODE}" == "double" ]; then
    HDF5_SCRIPT="data_to_hdf5_double.py"
    echo "当前模式：双臂 (double)"
else
    echo "错误: 参数只能是 'single' 或 'double'"
    exit 1
fi

case "${CAMERA_PRESET}" in
    three_camera)
        CAMERA_COLOR_NAMES=(global_camera left_wrist_camera right_wrist_camera)
        VALID_CAMERA_DIR="left_wrist_camera"
        ;;
    two_camera_debug)
        CAMERA_COLOR_NAMES=(global_camera left_wrist_camera)
        VALID_CAMERA_DIR="left_wrist_camera"
        ;;
    global_only)
        CAMERA_COLOR_NAMES=(global_camera)
        VALID_CAMERA_DIR="global_camera"
        ;;
    left_wrist_only)
        CAMERA_COLOR_NAMES=(left_wrist_camera)
        VALID_CAMERA_DIR="left_wrist_camera"
        ;;
    *)
        echo "错误: CAMERA_PRESET 只能是 three_camera、two_camera_debug、global_only 或 left_wrist_only"
        exit 1
        ;;
esac

dataPath="${DATA_PATH}"
current_times=$(date +"%y-%m-%d")
id=0
# 读取 id 序列号
read -r -p "请输入记录数据的 id 序列号:  " index_id
folder_name="$index_id-$current_times" # 根据 id 与 当前时间设置存储数据文件夹名字
MY_FOLDER_PATH="$dataPath/$folder_name"
mkdir -p "$MY_FOLDER_PATH"  # 添加生成文件夹的命令
folder_count="$(find "$MY_FOLDER_PATH" -maxdepth 1 -type d -name 'episode*' | wc -l | tr -d ' ')"
file_id=$((id + folder_count))
echo "记录的文件夹为：$folder_name"
echo "采集配置：${CAPTURE_CONFIG}"
echo "相机 preset：${CAMERA_PRESET}"
echo "输出目录：${MY_FOLDER_PATH}"

while true; do
    echo "----------------"
    echo "----------------"
    echo "----------------"
    echo -e "\033[32m今天总采集数量: $file_id"
    echo -e "\033[32m本次单采集数量: $id"
    echo -e "\033[32m采集时要注意动作平稳，时间控制在15s以上！！！"
    read -r -n 1 -p "按下 'enter' 开始采集数据, 按下 'Esc' 或 'Ctrl+C' 退出采集程序, 按下 'M' 删除失败数据: " key
    echo " \033[0m"
    case "$key" in
        $'\x1B') # ESC键的ASCII码是27（十六进制为\x1B）
            echo -e "\n退出程序..."
            break
            ;;
        
        m|M) # Delete键的ASCII码是127（十六进制为\x7F）
            id=$((id - 1))
            file_id=$((id + folder_count))
            # echo -e "$MY_FOLDER_PATH/episode$file_id"
            folder_path="$MY_FOLDER_PATH/episode$file_id"
            echo -e "\n删除文件: $folder_path"
            rm -rf "$folder_path"
            echo "删除成功"
            ;;

        '')
            # id加1
            echo -e "\nStarting roslaunch with id: $file_id..."
            
            echo -e "\n"
            read -r -p "请输入本次采集的任务描述 (instructions): " task_instruction
            
            if [ -z "$task_instruction" ]; then
                task_instruction="no instruction"
            fi
            # 使用current_time替换datasetDir中的agilex
            set_recording_gate true
            capture_args=(
                --config "${CAPTURE_CONFIG}" \
                --dataset-dir "$MY_FOLDER_PATH" \
                --episode-index "$file_id"
            )
            if [[ "${RETURN_HOME_ON_STOP}" == "true" || "${RETURN_HOME_ON_STOP}" == "1" ]]; then
                capture_args+=(
                    --return-home-on-stop
                    --return-home-service "${RETURN_HOME_SERVICE}"
                    --return-home-status-topic "${RETURN_HOME_STATUS_TOPIC}"
                    --return-home-timeout-sec "${RETURN_HOME_TIMEOUT_SEC}"
                )
                echo "本次采集按回车后：hybrid 双臂回原点，完成后自动停止采集。"
            fi
            "${ROS_PYTHON_BIN}" "${DATATOOLS_DIR}/capture_data.py" "${capture_args[@]}"

            # capture_data.py returns only after the operator stops saving and,
            # when enabled, after hybrid has completed the return-home path.
            # Keep the robot paused throughout sync/cleanup/HDF5 packaging.
            set_recording_gate false

            # 同步数据
            "${ROS_PYTHON_BIN}" "${DATATOOLS_DIR}/data_sync.py" \
                --dataset-dir "$MY_FOLDER_PATH" \
                --episode-index "$file_id" \
                --config "${CAPTURE_CONFIG}"
            "${ROS_PYTHON_BIN}" "${SCRIPT_DIR}/clean_file_new.py" "$MY_FOLDER_PATH" "$file_id"
            
            echo "开始检测数据有效性"
            # valid_file_count=$(ls -l $MY_FOLDER_PATH/episode$file_id/camera/color/camera_realsense_c | wc -l)
            # valid_file_count=$(ls -l $MY_FOLDER_PATH/episode$file_id/camera/color/pikaGripperFisheyeCamera | wc -l)
            valid_dir="$MY_FOLDER_PATH/episode$file_id/camera/color/${VALID_CAMERA_DIR}"
            if [ -d "$valid_dir" ]; then
                valid_file_count="$(find "$valid_dir" -maxdepth 1 -type f -name '*.jpg' | wc -l | tr -d ' ')"
                echo "记录数据总帧数为： ${valid_file_count}"
            else
                echo "警告：未找到 ${valid_dir}"
            fi
            
            "${HDF5_PYTHON_BIN}" "${DATATOOLS_DIR}/${HDF5_SCRIPT}" \
                --language_instruction "$task_instruction" \
                --datasetDir "$MY_FOLDER_PATH" \
                --episodeIndex "$file_id" \
                --cameraColorNames "${CAMERA_COLOR_NAMES[@]}" \
                --gripperEncoderNames l r \
                --armJointStateNames directSdkJoint \
                --armEndPoseNames l r
            id=$((id + 1))
            file_id=$((id + folder_count))
            ;;
    esac
done
