import os
import sys
import csv
from itertools import zip_longest

def get_timestamp(filename):
    '''
    提取时间戳
    '''
    try:
        name = os.path.splitext(filename)[0]
        return float(name)
    except ValueError:
        return 0.0

def save_combined_csv(sync_data, output_path):
    """
    将字典格式的 sync_data {文件夹路径: [文件名列表]} 
    保存为 CSV 文件，每一列是一个文件夹
    """
    if not sync_data:
        return

    headers = list(sync_data.keys())
    columns = [sync_data[h] for h in headers]
    
    rows = zip_longest(*columns, fillvalue='')

    try:
        with open(output_path, 'w', encoding='utf-8-sig', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([os.path.basename(h) for h in headers])
            writer.writerows(rows)
    except Exception as e:
        print(f"保存 CSV 失败: {e}")

def clean_folder(episode_path):
    print("清理多余数据")
    
    sync_data = {}
    folder_list = []

    for root, dirs, files in os.walk(episode_path):
        sync_file_path = os.path.join(root, 'sync.txt')
        if os.path.exists(sync_file_path):
            with open(sync_file_path, 'r', encoding='utf-8') as f:
                lines = [line.strip() for line in f.readlines() if line.strip()]
                if lines:
                    sync_data[root] = lines
                    folder_list.append(root)

    if not sync_data:
        print("未找到有效的 sync.txt 数据。")
        return

    start_timestamps = {folder: get_timestamp(lines[0]) for folder, lines in sync_data.items()}
    global_latest_start = max(start_timestamps.values())


    for folder, lines in sync_data.items():
        while len(lines) > 1:
            next_frame_ts = get_timestamp(lines[1])
            if next_frame_ts <= global_latest_start:
                lines.pop(0)
            else:
                current_frame_ts = get_timestamp(lines[0])
                if abs(next_frame_ts - global_latest_start) < abs(current_frame_ts - global_latest_start):
                    lines.pop(0)
                break

    min_len = min(len(lines) for lines in sync_data.values())
    for folder in sync_data:
        sync_data[folder] = sync_data[folder][:min_len]

    after_csv_path = os.path.join(episode_path, "sync_alignment.csv")
    save_combined_csv(sync_data, after_csv_path)

    for folder, final_files in sync_data.items():
        sync_file_path = os.path.join(folder, 'sync.txt')
        
        with open(sync_file_path, 'w', encoding='utf-8') as f:
            for name in final_files:
                f.write(name + '\n')
        
        keep_set = set(final_files)
        keep_set.add('sync.txt')
        
        all_items = os.listdir(folder)
        delete_count = 0
        for item in all_items:
            item_path = os.path.join(folder, item)
            if os.path.isfile(item_path) and item not in keep_set:
                try:
                    os.remove(item_path)
                    delete_count += 1
                except Exception as e:
                    print(f"错误: 无法删除 {item_path}, {e}")

def main():
    if len(sys.argv) != 3:
        print("用法: python cleaner.py <文件夹路径>")
        return
    
    folder_path = sys.argv[1]
    episode_id = "episode" +sys.argv[2]
    episode_path = os.path.join(folder_path, episode_id)
    if not os.path.exists(episode_path):
        print(f"错误: 路径 '{episode_path}' 不存在")
        return
    
    if not os.path.isdir(episode_path):
        print(f"错误: '{episode_path}' 不是一个文件夹")
        return
    
    clean_folder(episode_path)
    print("清理完成")

if __name__ == "__main__":
    main()