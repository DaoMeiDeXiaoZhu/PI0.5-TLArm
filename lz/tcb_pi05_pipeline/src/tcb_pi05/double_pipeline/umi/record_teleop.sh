#!/bin/bash
source ~/lerobot/umi/pika_ros/install/setup.sh
dataPath="./pika_data"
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
            ros2 launch data_tools run_data_capture.launch.py type:=aloha datasetDir:=$MY_FOLDER_PATH episodeIndex:=$file_id
            
            # 同步数据
            ros2 launch data_tools run_data_sync.launch.py type:=aloha datasetDir:=$MY_FOLDER_PATH episodeIndex:=$file_id
            python3 clean_file_new.py $MY_FOLDER_PATH $file_id
            
            echo "开始检测数据有效性"
            # valid_file_count=$(ls -l $MY_FOLDER_PATH/episode$file_id/camera/color/camera_realsense_c | wc -l)
            valid_file_count=$(ls -l $MY_FOLDER_PATH/episode$file_id/camera/color/pikaGripperFisheyeCamera | wc -l)
            echo "记录数据总帧数为： $((valid_file_count-1))"
            
            python3 /home/user/lerobot/umi/datatools/data_to_hdf5_teleop.py --language_instruction "$task_instruction" --datasetDir "$MY_FOLDER_PATH" --episodeIndex "$file_id" 
            id=$((id + 1))
            file_id=$(expr $id + $folder_count)
            ;;
    esac
done

