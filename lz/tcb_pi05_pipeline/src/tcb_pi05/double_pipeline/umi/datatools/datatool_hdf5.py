import h5py
import base64
import cv2
import os
import tempfile

import h5py
import numpy as np

def print_structure_porcess(name, obj):
    indent = "  " * name.count('/')
    if isinstance(obj, h5py.Group):
        print(f"{indent}📂 {name}/")
    else:
        print(f"{indent}📄 {name} | shape: {obj.shape} | dtype: {obj.dtype}")

def print_structure(file_path):
    '''
    该函数用于打印hdf5格式文件的字段结构
    input:
    file_path: hdf5文件路径
    '''
    with h5py.File(file_path, 'r') as f:
        print(f"File: {file_path}")
        f.visititems(print_structure_porcess)

def print_data(file_path,key):
    '''
    该函数用于打印hdf5文件对应字段key的内容
    input:
    file_path: hdf5文件路径
    key: 字段名称(str)
    '''
    with h5py.File(file_path, 'r') as f:

        ds = f[key]
        data = ds[()] if ds.ndim == 0 else ds[:]
        
        print(f"--- 字段: {key} ---")
        print(f"数据类型: {type(data)}")
        if isinstance(data, (list, np.ndarray)):
            print(f"数据长度: {len(data)}")
            print("前5条数据内容:")
            for item in data[:20]:
                if isinstance(item, bytes):
                    print(item.decode('utf-8'))
                else:
                    print(item)
        else:
            print("数据内容:")
            print(data)

def play_video_from_hdf5(file_path, video_key):
    """
    该文件用于播放hdf5文件中对应字段的视频数据
    hdf5_path: hdf5文件路径
    video_key: 视频数据字段
    """
    with h5py.File(file_path, 'r') as f:
        if video_key not in f:
            print(f"错误: 键名 '{video_key}' 不在 HDF5 文件中")
            print("可用键名:", list(f.keys()))
            return
        video_b64 = f[video_key][()]
        
        if isinstance(video_b64, bytes):
            video_b64 = video_b64.decode('utf-8')

    video_binary = base64.b64decode(video_b64)
    with tempfile.NamedTemporaryFile(suffix='.mp4', delete=False) as temp_video:
        temp_video.write(video_binary)
        temp_video_path = temp_video.name
        print(f"临时视频文件保存在: {temp_video_path}") 
    cap = cv2.VideoCapture(temp_video_path)
    
    if not cap.isOpened():
        print("错误: 无法打开解码后的视频文件")
    else:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            cv2.imshow(f"HDF5 Video Player: {video_key}", frame)
            if cv2.waitKey(33) & 0xFF == ord('q'):
                break
    cap.release()
    cv2.destroyAllWindows()
    if os.path.exists(temp_video_path):
        os.remove(temp_video_path)

if __name__ == "__main__":
    file_path = "/home/ubuntu/lz/测试数据/episode118/data.hdf5"
    key = "joint"
    video_key = 'cameraColor/global_camera'
    print_structure(file_path)
    print_data(file_path,key)
    play_video_from_hdf5(file_path,video_key)
    #file_path = "/home/ubuntu/lz/tcb_pi05_pipeline/src/tcb_pi05/double_pipeline/umi/pika_data/3-26-07-10/episode0/data.hdf5"
    # video_key = "cameraColor/global_camera"
    #video_key = "cameraColor/left_wrist_camera"
    #video_key = "cameraColor/right_wrist_camera"

