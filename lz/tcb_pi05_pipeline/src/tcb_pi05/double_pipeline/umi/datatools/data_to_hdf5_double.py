#!/home/lin/miniconda3/envs/aloha/bin/python
# -- coding: UTF-8

import math
import os
import numpy as np
import h5py
import argparse
import json
import cv2
from scipy.spatial.transform import Rotation as R
import base64
import tempfile
import shutil
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.spatial.transform import Rotation as R
from data_process import process_single_folder

def visualize_hdf5_pose_double(hdf5_path, pose_key):
    """
    同时绘制左右臂轨迹
    """
    
    with h5py.File(hdf5_path, 'r') as f:
        if pose_key not in f:
            print(f"错误: {pose_key} 不在文件中")
            return
        data = f[pose_key][()]

    # --- 1. 提取数据 ---
    # 右臂数据 (0, 1, 2)
    pos_r = data[:, 0:3]
    # 左臂数据 (7, 8, 9) -> 切片是左闭右开，所以是 7:10
    pos_l = data[:, 7:10]
    
    T = len(data)
    print(f"读取到 {T} 帧数据")

    fig = plt.figure(figsize=(12, 8))

    def on_key(event):
        if event.key == 'enter':
            plt.close(fig)
    fig.canvas.mpl_connect('key_press_event', on_key)
    
    ax = fig.add_subplot(111, projection='3d')

    # --- 2. 绘制右臂轨迹 (红色系) ---
    ax.plot(pos_r[:, 0], pos_r[:, 1], pos_r[:, 2], color='red', alpha=0.6, label='Right Arm Trajectory', linewidth=2)
    ax.scatter(pos_r[0, 0], pos_r[0, 1], pos_r[0, 2], color='darkred', s=80, marker='o', label='Right Start')
    ax.scatter(pos_r[-1, 0], pos_r[-1, 1], pos_r[-1, 2], color='black', s=80, marker='x', label='Right End')

    # --- 3. 绘制左臂轨迹 (蓝色系) ---
    ax.plot(pos_l[:, 0], pos_l[:, 1], pos_l[:, 2], color='blue', alpha=0.6, label='Left Arm Trajectory', linewidth=2)
    ax.scatter(pos_l[0, 0], pos_l[0, 1], pos_l[0, 2], color='darkblue', s=80, marker='o', label='Left Start')
    ax.scatter(pos_l[-1, 0], pos_l[-1, 1], pos_l[-1, 2], color='black', s=80, marker='x', label='Left End')

    # --- 4. 设置坐标轴 ---
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_zlabel('Z (m)')
    ax.set_title(f"Dual Arm Endpose Visualization: {pose_key}")
    ax.legend()

    # --- 5. 自动调整坐标轴范围 (使其等比例显示) ---
    # 合并所有点以计算总的边界
    all_points = np.vstack([pos_r, pos_l])
    max_range = np.array([all_points[:,0].max()-all_points[:,0].min(), 
                          all_points[:,1].max()-all_points[:,1].min(), 
                          all_points[:,2].max()-all_points[:,2].min()]).max() / 2.0
    
    mid_x = (all_points[:,0].max()+all_points[:,0].min()) * 0.5
    mid_y = (all_points[:,1].max()+all_points[:,1].min()) * 0.5
    mid_z = (all_points[:,2].max()+all_points[:,2].min()) * 0.5
    
    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)

    plt.show()


def visualize_hdf5_pose(hdf5_path, pose_key):
    """
    hdf5_path: 文件路径
    pose_key: endpose 的路径
    """
    
    with h5py.File(hdf5_path, 'r') as f:
        if pose_key not in f:
            print(f"错误: {pose_key} 不在文件中")
            return
        data = f[pose_key][()]

    pos = data[:, :3]
    
    T = len(pos)
    print(f"读取到 {T} 帧数据")

    fig = plt.figure(figsize=(12, 8))

    def on_key(event):
        if event.key == 'enter':
            plt.close(fig)
    fig.canvas.mpl_connect('key_press_event', on_key)
    
    ax = fig.add_subplot(111, projection='3d')

    ax.plot(pos[:, 0], pos[:, 1], pos[:, 2], color='black', alpha=0.5, label='Trajectory')

    ax.scatter(pos[0, 0], pos[0, 1], pos[0, 2], color='green', s=100, label='Start')
    ax.scatter(pos[-1, 0], pos[-1, 1], pos[-1, 2], color='red', s=100, label='End')

    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_zlabel('Z (m)')
    ax.set_title(f"Endpose Visualization: {pose_key}")
    ax.legend()

    max_range = np.array([pos[:,0].max()-pos[:,0].min(), 
                          pos[:,1].max()-pos[:,1].min(), 
                          pos[:,2].max()-pos[:,2].min()]).max() / 2.0
    mid_x = (pos[:,0].max()+pos[:,0].min()) * 0.5
    mid_y = (pos[:,1].max()+pos[:,1].min()) * 0.5
    mid_z = (pos[:,2].max()+pos[:,2].min()) * 0.5
    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)

    plt.show()

def check_endpose_jumps(hdf5_path, pose_key, pos_threshold=0.05, rot_threshold=0.2):
    """
    hdf5_path: 文件路径
    pose_key: endpose 的路径，例如 'observations/ee_pose' 或 'action'
    pos_threshold: 位置跳变阈值 (单位通常是米，0.05表示5cm)
    rot_threshold: 旋转跳变阈值 (单位是弧度)
    """
    
    with h5py.File(hdf5_path, 'r') as f:
        if pose_key not in f:
            print(f"错误: 找不到键名 {pose_key}")
            return

        data = f[pose_key][()]
        
    if len(data.shape) != 2:
        print(f"数据维度异常: {data.shape}，预期为 (帧数, 维度)")
        return

    pos = data[:, :3]
    rot = data[:, 3:6]

    pos_diffs = np.linalg.norm(np.diff(pos, axis=0), axis=1)

    if rot.shape[1] == 3:
        rot_unwrapped = np.unwrap(rot, axis=0)
        rot_diffs = np.linalg.norm(np.diff(rot_unwrapped, axis=0), axis=1)
    elif rot.shape[1] == 4: # 四元数
        rot_diffs = []
        for i in range(len(rot) - 1):
            q1 = rot[i]
            q2 = rot[i+1]
            dot = np.abs(np.sum(q1 * q2))
            dot = np.clip(dot, 0, 1.0)
            angle = 2 * np.arccos(dot) 
            rot_diffs.append(angle)
        rot_diffs = np.array(rot_diffs)
    else:
        rot_diffs = np.linalg.norm(np.diff(rot, axis=0), axis=1)
    pos_jumps = np.where(pos_diffs > pos_threshold)[0]
    rot_jumps = np.where(rot_diffs > rot_threshold)[0]
    print(f"--- 检测报告: {pose_key} ---")
    print(f"总帧数: {len(data)}")
    
    if len(pos_jumps) > 0:
        print(f"⚠️ 发现 {len(pos_jumps)} 处【位置】跳变:")
        for idx in pos_jumps:
            print(f"  帧 {idx} -> {idx+1}: 距离 = {pos_diffs[idx]:.4f}")
    else:
        print("✅ 位置数据平滑")

    if len(rot_jumps) > 0:
        print(f"⚠️ 发现 {len(rot_jumps)} 处【旋转】跳变:")
        for idx in rot_jumps:
            print(f"  帧 {idx} -> {idx+1}: 弧度差 = {rot_diffs[idx]:.4f}")
    else:
        print("✅ 旋转数据平滑")

    fig = plt.figure(figsize=(12, 6))

    def on_key(event):
        if event.key == 'enter':
            plt.close(fig)

    fig.canvas.mpl_connect('key_press_event', on_key)
    
    plt.subplot(2, 1, 1)
    plt.plot(pos_diffs, label='Position Delta')
    plt.axhline(y=pos_threshold, color='r', linestyle='--', label='Threshold')
    plt.title("Position Changes Between Frames")
    plt.ylabel("Distance (m)")
    plt.legend()

    plt.subplot(2, 1, 2)
    plt.plot(rot_diffs, label='Rotation Delta', color='orange')
    plt.axhline(y=rot_threshold, color='r', linestyle='--', label='Threshold')
    plt.title("Rotation Changes Between Frames")
    plt.ylabel("Angle (rad)")
    plt.legend()

    plt.tight_layout()
    plt.show()

def process_PointCloud(pointcloud_dir_list,data_dict):
    data_dict["PointCloudData"] = 0.0
    return data_dict

def process_Lidar(lidar_dir_list,data_dict):
    data_dict["Lidar"] = 0.0
    return data_dict

def safe_get_joint_data(file_path):
    data = {}
    try:
        with open(file_path, 'r') as f:
            try:
                data = json.load(f)
            except Exception as e:
                print(f"Error reading {file_path}: {e}")
    except:
        data['x'] = 0.0
        data['y'] = 0.0
        data['z'] = 0.0
        data['roll'] = 0.0
        data['pitch'] = 0.0
        data['yaw'] = 0.0
    return data

def safe_get_W2_joint_data(file_path):
    try:
        with open(file_path, 'r') as f:
            try:
                data = json.load(f)
            except Exception as e:
                print(f"Error reading {file_path}: {e}")
        names = data.get('name', [])
        positions = data.get('position', [])
        joint_dict = dict(zip(names, positions))
        left_joint_names = [f"left_tl_robot_joint{i}" for i in range(1, 8)]
        right_joint_names = [f"right_tl_robot_joint{i}" for i in range(1, 8)]

        left_arm_data = [joint_dict.get(name, 0.0) for name in left_joint_names]
        right_arm_data = [joint_dict.get(name, 0.0) for name in right_joint_names]
    except:
        left_arm_data = [0] * 7
        right_arm_data = [0] * 7
    return left_arm_data, right_arm_data

def process_joint_W2(joint_dir_list,gripper_dir_list, data_dict):
    '''
    该函数用于处理W2机器人关节姿态和griiper数据
    输入：
    endpose_dir_list: list 末端位置文件夹路径列表
    gripper_dir_list: list gripper文件夹路径列表
    key_name: str 保存的键名称
    data_dict: dict: 用于转化HDF5格式的字典

    输出：
    data_dict: dict 用于转化HDF5格式的字典
    '''
    gripper_dir_l = ''
    gripper_dir_r = ''
    min_frames = float('inf')
    for i, directory in enumerate(joint_dir_list):

        if not os.path.exists(directory):
            print(f"Warning: Directory not found: {directory}")
            continue
        json_files = [f for f in os.listdir(directory) if f.endswith('.json')]

        
        try:
            json_files.sort(key=lambda x: float(os.path.splitext(x)[0]))
        except ValueError:
            json_files.sort()
        min_frames = min(min_frames, len(json_files))
        joint_dir = directory
        joint = json_files

    for i, directory in enumerate(gripper_dir_list):

        if not os.path.exists(directory):
            print(f"Warning: Directory not found: {directory}")
            continue
        json_files = [f for f in os.listdir(directory) if f.endswith('.json')]

        
        try:
            json_files.sort(key=lambda x: float(os.path.splitext(x)[0]))
        except ValueError:
            json_files.sort()
        if directory.endswith('r'):
            gripper_dir_r = directory
            gripper_r = json_files
        else:
            gripper_dir_l = directory
            gripper_l = json_files
        if json_files:
            min_frames = min(min_frames, len(json_files))

    try:
        joint = joint[:min_frames]
    except:
        joint= ['0'] * min_frames

    try:
        gripper_r = gripper_r[:min_frames]
    except:
        gripper_r = ['0'] * min_frames

    try:
        gripper_l = gripper_l[:min_frames]
    except:
        gripper_l = ['0'] * min_frames


    joint_degs = []

    for jointename, grippername_l,grippername_r in zip(joint, gripper_l,gripper_r):
        joint_path = os.path.join(joint_dir, jointename)
        gripper_path_l = os.path.join(gripper_dir_l, grippername_l)
        gripper_path_r = os.path.join(gripper_dir_r, grippername_r)

        data_l,data_r = safe_get_W2_joint_data(joint_path)

        gripper_data_l = safe_get_joint_data(gripper_path_l)
        gripper_data_r = safe_get_joint_data(gripper_path_r)
        
        joint_deg = [
            data_l[0],data_l[1],data_l[2],data_l[3],data_l[4],data_l[5],data_l[6], 
            gripper_data_l.get('angle', 0.0),
            data_r[0],data_r[1],data_r[2],data_r[3],data_r[4],data_r[5],data_r[6], 
            gripper_data_r.get('angle', 0.0)
        ]
        joint_degs.append(joint_deg)
    data_dict['joint'] = np.array(joint_degs, dtype=np.float32)

    return data_dict


def process_joint(joint_dir_list,gripper_dir_list, data_dict):
    '''
    处理关节数据预留函数
    '''
    '''
    该函数用于处理末端位置和griiper数据
    输入：
    endpose_dir_list: list 末端位置文件夹路径列表
    gripper_dir_list: list gripper文件夹路径列表
    key_name: str 保存的键名称
    data_dict: dict: 用于转化HDF5格式的字典

    输出：
    data_dict: dict 用于转化HDF5格式的字典
    '''
    dir_l = ''
    dir_r = ''
    gripper_dir_l = ''
    gripper_dir_r = ''
    min_frames = float('inf')
    for i, directory in enumerate(joint_dir_list):

        if not os.path.exists(directory):
            print(f"Warning: Directory not found: {directory}")
            continue
        json_files = [f for f in os.listdir(directory) if f.endswith('.json')]

        
        try:
            json_files.sort(key=lambda x: float(os.path.splitext(x)[0]))
        except ValueError:
            json_files.sort()
        min_frames = min(min_frames, len(json_files))
        if directory.endswith('r'):
            joint_dir_r = directory
            joint_r = json_files
        else:
            joint_dir_l = directory
            joint_l = json_files

    for i, directory in enumerate(gripper_dir_list):

        if not os.path.exists(directory):
            print(f"Warning: Directory not found: {directory}")
            continue
        json_files = [f for f in os.listdir(directory) if f.endswith('.json')]

        
        try:
            json_files.sort(key=lambda x: float(os.path.splitext(x)[0]))
        except ValueError:
            json_files.sort()
        if directory.endswith('r'):
            gripper_dir_r = directory
            gripper_r = json_files
        else:
            gripper_dir_l = directory
            gripper_l = json_files
        if json_files:
            min_frames = min(min_frames, len(json_files))

    try:
        joint_r = joint_r[:min_frames]
    except:
        joint_r= ['0'] * min_frames

    try:
        joint_l = joint_l[:min_frames]
    except:
        joint_l= ['0'] * min_frames

    try:
        gripper_r = gripper_r[:min_frames]
    except:
        gripper_r = ['0'] * min_frames

    try:
        gripper_l = gripper_l[:min_frames]
    except:
        gripper_l = ['0'] * min_frames


    joint_degs = []

    for jointename_l, grippername_l,jointename_r,grippername_r in zip(joint_l, gripper_l,joint_r,gripper_r):
        joint_path = os.path.join(joint_dir_l, jointename_l)
        gripper_path = os.path.join(gripper_dir_l, grippername_l)
        joint_path = os.path.join(joint_dir_r, jointename_r)
        gripper_path = os.path.join(gripper_dir_r, grippername_r)

        data_l = safe_get_joint_data(joint_path)
        gripper_data_l = safe_get_joint_data(gripper_path)
        data_l = data_l.get('position', 0.0)

        data_r = safe_get_joint_data(joint_path)
        gripper_data_r = safe_get_joint_data(gripper_path)
        data_r = data_r.get('position', 0.0)
        
        joint_deg = [
            data_l[0],data_l[1],data_l[2],data_l[3],data_l[4],data_l[5],data_l[6], 
            gripper_data_l.get('angle', 0.0),
            data_r[0],data_r[1],data_r[2],data_r[3],data_r[4],data_r[5],data_r[6], 
            gripper_data_r.get('angle', 0.0)
        ]
        joint_degs.append(joint_deg)
    data_dict['joint'] = np.array(joint_degs, dtype=np.float32)

    return data_dict


def process_hand(hand_dir_list, data_dict):
    '''
    处理灵巧手数据预留函数
    '''
    data_dict["hand/left"] = 0.0
    data_dict["hand/right"] = 0.0
    return data_dict

def process_depth_video(file_names,key_name,data_dict):
    for i, cam_name in enumerate(file_names):
        data_dict[f'{key_name}/gray_{cam_name}'] = 0
    return data_dict
def process_video(file_dirs,file_names,key_name,data_dict):
    '''
    该函数用于处理所有图像数据
    输入:
    file_dirs: list 希望处理的文件夹路径列表
    file_names: list 希望处理的文件夹名称列表
    key_name: str 保存的键名称
    data_dict: dict 用于转化HDF5格式的字典

    输出：
    data_dict: dict 用于转化HDF5格式的字典
    '''
    min_frames = float('inf')
    all_cameras_filenames = []
    all_cameras_full_paths = []
    print(f'正在处理{key_name}数据')
    for i, cam_dir in enumerate(file_dirs):
        if not os.path.exists(cam_dir):
            print(f"Error: Directory not found: {cam_dir}")
            return

        images = [f for f in os.listdir(cam_dir) if f.endswith(('.jpg', '.png', '.jpeg'))]
        images.sort()
        
        all_cameras_filenames.append(images)
        all_cameras_full_paths.append([os.path.join(cam_dir, img) for img in images])

        min_frames = min(min_frames, len(images))

    if min_frames == 0 or min_frames == float('inf'):
        print("No images found!")
        return
    
    total_num = len(file_names)
    for i, cam_name in enumerate(file_names):
        cam_dir = file_dirs[i]
        sync_file_path = os.path.join(cam_dir, "sync.txt")
        
        aligned_filenames = all_cameras_filenames[i][:min_frames]
        
        with open(sync_file_path, 'w') as f:
            for name in aligned_filenames:
                f.write(name + '\n')
        # print(f"Generated: {sync_file_path}")
        video = images_to_base64_video(cam_dir,aligned_filenames)
        print(f'已处理{i+1}/{total_num}视频')

        data_dict[f'{key_name}/{cam_name}'] = video

        # if os.path.exists(elf.cameraColorConfigDirs[i]):
        #     with open(elf.cameraColorConfigDirs[i], 'r') as f:
        #         config = json.load(f)
        #         data_dict[f'camera/colorIntrinsic/{cam_name}'] = np.array(config["K"]).reshape(3, 3)
        #         pf = config["parent_frame"]
        #         extrinsic = create_transformation_matrix(pf['x'], pf['y'], pf['z'], pf['roll'], pf['pitch'], pf['yaw'])
        #         data_dict[f'camera/colorExtrinsic/{cam_name}'] = extrinsic
        # 以上部分用于加入相机位姿数据，暂时无该需求
    return data_dict

def safe_get_endpose_data(file_path):
    data = {}
    try:
        with open(file_path, 'r') as f:
            try:
                data = json.load(f)
            except Exception as e:
                print(f"Error reading {file_path}: {e}")
    except:
        data['x'] = 0.0
        data['y'] = 0.0
        data['z'] = 0.0
        data['roll'] = 0.0
        data['pitch'] = 0.0
        data['yaw'] = 0.0
    return data

def process_endpose(endpose_dir_list, gripper_dir_list, key_name, data_dict):
    '''
    该函数用于处理末端位置和griiper数据
    输入：
    endpose_dir_list: list 末端位置文件夹路径列表
    gripper_dir_list: list gripper文件夹路径列表
    key_name: str 保存的键名称
    data_dict: dict: 用于转化HDF5格式的字典

    输出：
    data_dict: dict 用于转化HDF5格式的字典
    '''
    dir_l = ''
    dir_r = ''
    gripper_dir_l = ''
    gripper_dir_r = ''
    min_frames = float('inf')
    for i, directory in enumerate(endpose_dir_list):

        if not os.path.exists(directory):
            print(f"Warning: Directory not found: {directory}")
            continue
        json_files = [f for f in os.listdir(directory) if f.endswith('.json')]

        
        try:
            json_files.sort(key=lambda x: float(os.path.splitext(x)[0]))
        except ValueError:
            json_files.sort()
        min_frames = min(min_frames, len(json_files))
        if directory.endswith('r'):
            dir_r = directory
            endpose_r = json_files
        else:
            dir_l = directory
            endpose_l = json_files

    for i, directory in enumerate(gripper_dir_list):

        if not os.path.exists(directory):
            print(f"Warning: Directory not found: {directory}")
            continue
        json_files = [f for f in os.listdir(directory) if f.endswith('.json')]

        
        try:
            json_files.sort(key=lambda x: float(os.path.splitext(x)[0]))
        except ValueError:
            json_files.sort()
        min_frames = min(min_frames, len(json_files))
        if directory.endswith('r'):
            gripper_dir_r = directory
            gripper_r = json_files
        else:
            gripper_dir_l = directory
            gripper_l = json_files

    try:
        endpose_l = endpose_l[:min_frames]
    except:
        endpose_l = ['0'] * min_frames

    try:
        endpose_r = endpose_r[:min_frames]
    except:
        endpose_r = ['0'] * min_frames

    try:
        gripper_l = gripper_l[:min_frames]
    except:
        gripper_l = ['0'] * min_frames
    
    try:
        gripper_r = gripper_r[:min_frames]
    except:
        gripper_r = ['0'] * min_frames

    poses = []

    for endposename_l, endposename_r, grippername_l, grippername_r in zip(endpose_l, endpose_r, gripper_l, gripper_r):
        endpos_path_l = os.path.join(dir_l, endposename_l)
        endpos_path_r = os.path.join(dir_r, endposename_r)
        gripper_path_l = os.path.join(gripper_dir_l, grippername_l)
        gripper_path_r = os.path.join(gripper_dir_r, grippername_r)

        data_l = safe_get_endpose_data(endpos_path_l)
        data_r = safe_get_endpose_data(endpos_path_r)
        gripper_data_l = safe_get_endpose_data(gripper_path_l)
        gripper_data_r = safe_get_endpose_data(gripper_path_r)

        pose = [
            data_l.get('x', 0.0), data_l.get('y', 0.0), data_l.get('z', 0.0),
            data_l.get('roll', 0.0), data_l.get('pitch', 0.0), data_l.get('yaw', 0.0), 
            gripper_data_l.get('angle', 0.0),
            data_r.get('x', 0.0), data_r.get('y', 0.0), data_r.get('z', 0.0),
            data_r.get('roll', 0.0), data_r.get('pitch', 0.0), data_r.get('yaw', 0.0),
              gripper_data_r.get('angle', 0.0)
        ]
        poses.append(pose)
    data_dict[key_name] = np.array(poses, dtype=np.float32)

    return data_dict

def images_to_base64_video(image_folder, images, fps=30):
    with tempfile.NamedTemporaryFile(suffix='.mp4', delete=False) as temp_video:
        temp_video_path = temp_video.name

    first_frame = cv2.imread(os.path.join(image_folder, images[0]))
    height, width, _  = first_frame.shape

    fourcc = cv2.VideoWriter_fourcc(*'mp4v') 
    video = cv2.VideoWriter(temp_video_path, fourcc, fps, (width, height))

    for image in images:
        img_path = os.path.join(image_folder, image)
        video.write(cv2.imread(img_path))

    video.release()

    with open(temp_video_path, "rb") as f:
        video_binary = f.read()
        base64_string = base64.b64encode(video_binary).decode('utf-8')

    os.remove(temp_video_path)

    return base64_string

def create_transformation_matrix(x, y, z, roll, pitch, yaw):
    """根据位姿参数创建 4x4 变换矩阵（用于外参）"""
    transformation_matrix = np.eye(4)
    A, B = np.cos(yaw), np.sin(yaw)
    C, D = np.cos(pitch), np.sin(pitch)
    E, F = np.cos(roll), np.sin(roll)
    transformation_matrix[0, 0:3] = [A*C, A*D*F - B*E, B*F + A*D*E]
    transformation_matrix[1, 0:3] = [B*C, A*E + B*D*F, B*D*E - A*F]
    transformation_matrix[2, 0:3] = [-D, C*F, C*E]
    transformation_matrix[0:3, 3] = [x, y, z]
    return transformation_matrix

class Operator:
    def __init__(self, args):
        self.args = args
        self.episodeDir = os.path.join(self.args.datasetDir, f"episode{self.args.episodeIndex}")

        self.cameraPointCloudDirs = [os.path.join(self.episodeDir, "camera/pointCloud/" + self.args.cameraPointCloudNames[i] + ("-normalization" if self.args.useCameraPointCloudNormalization else "")) for i in range(len(self.args.cameraPointCloudNames))]
        self.lidarPointCloudDirs = [os.path.join(self.episodeDir, "lidar/pointCloud/" + self.args.lidarPointCloudNames[i]) for i in range(len(self.args.lidarPointCloudNames))]
        
        self.cameraColorDirs = [os.path.join(self.episodeDir, "camera/color", name) for name in self.args.cameraColorNames]
        self.cameraDepthDirs = [os.path.join(self.episodeDir, "camera/depth/" + self.args.cameraDepthNames[i]) for i in range(len(self.args.cameraDepthNames))]

        self.localizationPoseDirs = [os.path.join(self.episodeDir, "localization/pose/" + self.args.localizationPoseNames[i]) for i in range(len(self.args.localizationPoseNames))]
        self.gripperEncoderDirs = [os.path.join(self.episodeDir, "gripper/encoder/" + self.args.gripperEncoderNames[i]) for i in range(len(self.args.gripperEncoderNames))]

        self.armJointStateDirs = [os.path.join(self.episodeDir, "arm/jointState/" + self.args.armJointStateNames[i]) for i in range(len(self.args.armJointStateNames))]
        self.armEndPoseDirs = [os.path.join(self.episodeDir, "arm/endPose/" + self.args.armEndPoseNames[i]) for i in range(len(self.args.armEndPoseNames))]

        self.handFingerAbductionDirs = [os.path.join(self.episodeDir, "arm/FingerAbduction/" + self.args.handFingerAbductionNames[i]) for i in range(len(self.args.handFingerAbductionNames))]

        self.instructionsPath = os.path.join(self.args.datasetDir, "instructions.npy")
        self.dataFile = os.path.join(self.episodeDir, "data.hdf5")

    def process(self):
        data_dict = {'instruction': self.instructionsPath}
        data_dict['language_instruction'] = str(self.args.language_instruction)

        data_dict = process_PointCloud(self.cameraPointCloudDirs, data_dict)
        data_dict = process_Lidar(self.lidarPointCloudDirs, data_dict)

        data_dict = process_video(self.cameraColorDirs,self.args.cameraColorNames,'cameraColor', data_dict)
        data_dict = process_depth_video(self.args.cameraDepthNames, 'cameraDepth', data_dict)
        # data_dict = process_video(self.cameraDepthDirs,self.args.cameraDepthNames,'cameraDepth', data_dict)

        data_dict = process_endpose(self.armEndPoseDirs,self.gripperEncoderDirs, 'eef_pose', data_dict)
        if len(self.armJointStateDirs) == 1 or self.args.armJointStateNames[0].startswith('w2'):    
            data_dict = process_joint_W2(self.armJointStateDirs,self.gripperEncoderDirs, data_dict)
        else:
            data_dict = process_joint(self.armJointStateDirs,self.gripperEncoderDirs, data_dict)
        data_dict = process_hand(self.handFingerAbductionDirs, data_dict)

        data_dict['cmd_vel'] = [0,0]
        data_dict['start_index'] = 0
        data_dict['keyframes'] = 0

        with h5py.File(self.dataFile, 'w') as root:
            for key, value in data_dict.items():
                root.create_dataset(key, data=value)
        
        self.cleanup()
        process_single_folder(self.episodeDir)

        POSE_KEY = 'eef_pose' 

        check_endpose_jumps(self.dataFile,POSE_KEY)
        visualize_hdf5_pose_double(self.dataFile,POSE_KEY)
        # visualize_hdf5_pose(self.dataFile,POSE_KEY)

    def cleanup(self):
        """
        该函数是为了删除除了指定文件以外的所有文件和文件夹
        """
        keep_files = ["data.hdf5", "instructions.json", "statistic.txt", "sync_alignment.csv"]
        print(f"正在清理目录: {self.episodeDir}")
        
        for item in os.listdir(self.episodeDir):
            item_path = os.path.join(self.episodeDir, item)
            
            if item in keep_files:
                continue
            
            try:
                if os.path.isfile(item_path) or os.path.islink(item_path):
                    os.unlink(item_path)
                elif os.path.isdir(item_path):
                    shutil.rmtree(item_path)
            except Exception as e:
                print(f"删除 {item_path} 失败. 原因: {e}")

def get_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument('--datasetDir', type=str, default="/home/user/pika_data")
    parser.add_argument('--episodeIndex', type=int, default=-1)

    parser.add_argument('--language_instruction', type=str, default="no instruction")

    parser.add_argument('--cameraPointCloudNames', action='store', type=str, help='cameraPointCloudNames',
                        default=['pikaDepthCamera'], required=False)
    parser.add_argument('--useCameraPointCloud', action='store', type=bool, help='useCameraPointCloud',
                        default=True, required=False)
    parser.add_argument('--useCameraPointCloudNormalization', action='store', type=bool, help='useCameraPointCloudNormalization',
                        default=True, required=False)
    
    parser.add_argument('--lidarPointCloudNames', action='store', type=str, help='lidarPointCloudNames',
                        default=[], required=False)

    # parser.add_argument('--cameraColorNames', nargs='+', default=['pikaDepthCamera_l', 'pikaDepthCamera_r','pikaFisheyeCamera_l','pikaFisheyeCamera_r','435CenterCamera'])
    parser.add_argument('--cameraColorNames', nargs='+', default=['global_camera', 'left_wrist_camera', 'right_wrist_camera'])
    parser.add_argument('--cameraDepthNames', action='store', type=str, help='cameraDepthNames',
                        default=['pikaDepthCamera','pikaDepthCamera'], required=False)
    
    # parser.add_argument('--localizationPoseNames', action='store', type=str, help='localizationPoseNames',
    #                 default=['pika_l', 'pika_r'], required=False)
    # parser.add_argument('--gripperEncoderNames', action='store', type=str, help='gripperEncoderNames',
    #                 default=['pika_l', 'pika_r'], required=False)
    
    parser.add_argument('--localizationPoseNames', action='store', type=str, help='localizationPoseNames',
                    default=['machineArmEffpose_l','machineArmEffpose_r'], required=False)
    parser.add_argument('--gripperEncoderNames', nargs='+', help='gripperEncoderNames',
                    default=['l', 'r'], required=False)
    
    parser.add_argument('--armJointStateNames', nargs='+', help='armJointStateNames',
                        default=['directSdkJoint'], required=False)
    parser.add_argument('--armEndPoseNames', nargs='+', help='armEndPoseNames',
                        default=['l','r'], required=False)
    
    parser.add_argument('--handFingerAbductionNames', action='store', type=str, help='armEndPoseNames',
                        default=[], required=False)

    return parser.parse_args()

def main():
    args = get_arguments()
    
    if args.episodeIndex == -1:
        episodes = [int(f[7:]) for f in os.listdir(args.datasetDir) if f.startswith("episode") and os.path.isdir(os.path.join(args.datasetDir, f))]
        for idx in sorted(episodes):
            print(f"--- Processing Episode {idx} ---")
            args.episodeIndex = idx
            Operator(args).process()
    else:
        Operator(args).process()
    print("Done")

if __name__ == '__main__':
    main()
