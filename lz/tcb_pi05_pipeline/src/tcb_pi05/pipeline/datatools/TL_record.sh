#!/bin/bash
dataPath="/home/ubuntu/lz/tcb_pi05_pipeline/data/hdf5_data"
ROS_PYTHON_BIN="${DATATOOLS_ROS_PYTHON:-/usr/bin/python3}"
HDF5_PYTHON_BIN="${DATATOOLS_HDF5_PYTHON:-/home/ubuntu/miniconda3/envs/tl_lerobot/bin/python}"
# 验证模式：DATATOOLS_SKIP_CLEAN=1 时跳过 clean_file_new.py 与 data_to_hdf5，
# 保留每路话题的原始帧（不删除），用于排查"播放一跳一跳"是采集端丢帧还是同步逻辑导致。
SKIP_CLEAN="${DATATOOLS_SKIP_CLEAN:-0}"
current_times=$(date +"%y-%m-%d")
id=0
# 读取 id 序列号
read -p "请输入记录数据的 id 序列号:  " index_id
folder_name="$index_id-$current_times" # 根据 id 与 当前时间设置存储数据文件夹名字
MY_FOLDER_PATH="$dataPath/$folder_name"
mkdir -p $MY_FOLDER_PATH  # 添加生成文件夹的命令
folder_count=$(ls -l $MY_FOLDER_PATH | grep '^d' | wc -l)
file_id=$(expr $id + $folder_count)
echo "记录的文件夹为：$folder_name"

while true; do
    echo "----------------"
    echo "----------------"
    echo "----------------"
    echo -e "\033[32m今天总采集数量: $file_id"
    echo -e "\033[32m本次单采集数量: $id"
    echo -e "\033[32m采集时要注意动作平稳，时间控制在15s以上！！！"
    read -n 1 -p "按下 'enter' 开始采集数据, 按下 'Esc' 或 'Ctrl+C' 退出采集程序, 按下 'M' 删除失败数据: " key
    echo " \033[0m"
    case $key in
        $'\x1B') # ESC键的ASCII码是27（十六进制为\x1B）
            echo -e "\n退出程序..."
            break
            ;;
        
        m|M) # Delete键的ASCII码是127（十六进制为\x7F）
            id=$((id - 1))
            file_id=$(expr $id + $folder_count)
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
            read -p "请输入本次采集的任务描述 (instructions): " task_instruction
            
            if [ -z "$task_instruction" ]; then
                task_instruction="no instruction"
            fi
            # 使用current_time替换datasetDir中的agilex
            "$ROS_PYTHON_BIN" capture_data.py --dataset-dir $MY_FOLDER_PATH --episode-index $file_id || continue
            
            # 同步数据
            "$ROS_PYTHON_BIN" data_sync.py --dataset-dir $MY_FOLDER_PATH --episode-index $file_id || continue

            if [ "$SKIP_CLEAN" = "1" ]; then
                echo -e "\n\033[33m[验证模式] 已跳过 clean_file_new.py 与 data_to_hdf5，保留原始帧。\033[0m"
                echo -e "\033[33m排查目录: $MY_FOLDER_PATH/episode$file_id\033[0m"
                echo -e "\033[33m各路话题原始帧数:\033[0m"
                find "$MY_FOLDER_PATH/episode$file_id" -type d | while read d; do
                    n=$(ls -1 "$d" 2>/dev/null | grep -E '\.(jpg|json)$' | wc -l | tr -d ' ')
                    [ "$n" -gt 0 ] && echo "    $n  ${d#$MY_FOLDER_PATH/episode$file_id/}"
                done
            else
                "$ROS_PYTHON_BIN" clean_file_new.py $MY_FOLDER_PATH $file_id || continue

                echo "开始检测数据有效性"
                # valid_file_count=$(ls -l $MY_FOLDER_PATH/episode$file_id/camera/color/camera_realsense_c | wc -l)
                valid_file_count=$(ls -l $MY_FOLDER_PATH/episode$file_id/camera/color/wrist_camera | wc -l)
                echo "记录数据总帧数为： $((valid_file_count-1))"

                "$HDF5_PYTHON_BIN" data_to_hdf5_teleop.py --language_instruction "$task_instruction" --datasetDir "$MY_FOLDER_PATH" --episodeIndex "$file_id" || continue
            fi
            id=$((id + 1))
            file_id=$(expr $id + $folder_count)
            ;;
    esac
done
