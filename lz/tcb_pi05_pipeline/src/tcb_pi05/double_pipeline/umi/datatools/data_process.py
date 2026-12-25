import h5py
import numpy as np
import pandas as pd
import cv2
import json
import os
import base64
from tqdm import tqdm

JOINT_NAMES = [f"joint_{index}_rad" for index in range(1, 8)]
DUAL_ARM_JOINT_NAMES = (
    [f"left_joint_{index}_rad" for index in range(1, 8)]
    + [f"right_joint_{index}_rad" for index in range(1, 8)]
)
DEFAULT_JOINT_JUMP_THRESHOLD_RAD = 0.08


def decode_base64_to_rgb(base64_data):
    """
    解码 Base64 为 RGB uint8 数组
    """
    try:
        if base64_data is None:
            return np.zeros((480, 640, 3), dtype=np.uint8)
        if isinstance(base64_data, bytes):
            base64_data = base64_data.decode('utf-8')
        if "," in base64_data:
            base64_data = base64_data.split(",")[1]
        img_data = base64.b64decode(base64_data)
        nparr = np.frombuffer(img_data, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            return np.zeros((480, 640, 3), dtype=np.uint8)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    except Exception as e:
        return np.zeros((480, 640, 3), dtype=np.uint8)

def extract_timestamp(filename):
    """从类似 '1779853052.271249.jpg' 的字符串中提取浮点数时间戳"""
    if pd.isna(filename) or not isinstance(filename, str): return None
    parts = filename.split('.')
    if len(parts) >= 2:
        try:
            return float(f"{parts[0]}.{parts[1]}")
        except: return None
    return None

def get_detailed_stats(data, axis=0):
    """计算核心统计量：均值、标准差、极值、p01、p99"""
    data = np.asarray(data)
    if data.size == 0:
        return {
            "mean": [],
            "std": [],
            "min": [],
            "max": [],
            "p01": [],
            "p99": [],
        }
    return {
        "mean": np.mean(data, axis=axis).tolist(),
        "std": np.std(data, axis=axis).tolist(),
        "min": np.min(data, axis=axis).tolist(),
        "max": np.max(data, axis=axis).tolist(),
        "p01": np.percentile(data, 1, axis=axis).tolist(),
        "p99": np.percentile(data, 99, axis=axis).tolist(),
    }

def calculate_sharpness(img):
    """使用拉普拉斯方差计算图像清晰度"""
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    else:
        gray = img
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())

def get_array_stats(data_array):
    """计算通用的 均值、标准差、极值、p01、p99"""
    return {
        "mean": np.mean(data_array, axis=0).tolist(),
        "std": np.std(data_array, axis=0).tolist(),
        "min": np.min(data_array, axis=0).tolist(),
        "max": np.max(data_array, axis=0).tolist(),
        "p01": np.percentile(data_array, 1, axis=0).tolist(),
        "p99": np.percentile(data_array, 99, axis=0).tolist()
    }


def calculate_joint_jump_stats(joint_data, threshold_rad=DEFAULT_JOINT_JUMP_THRESHOLD_RAD, top_k=10):
    """统计相邻帧机械臂关节的跳变数量、占比和最大跳变位置。"""
    joint_data = np.asarray(joint_data, dtype=np.float32)
    if joint_data.ndim != 2 or joint_data.shape[1] < 7:
        return {
            "threshold_rad": float(threshold_rad),
            "error": f"expected joint shape [N, >=7], got {list(joint_data.shape)}",
        }

    if joint_data.shape[1] >= 16:
        joints = joint_data[:, [*range(0, 7), *range(8, 15)]]
        joint_names = DUAL_ARM_JOINT_NAMES
    else:
        joints = joint_data[:, :7]
        joint_names = JOINT_NAMES
    joint_dim = int(joints.shape[1])
    total_transitions = max(int(len(joints) - 1), 0)
    stats = {
        "threshold_rad": float(threshold_rad),
        "joint_names": joint_names,
        "total_frames": int(len(joints)),
        "total_transitions": total_transitions,
        "finite": bool(np.isfinite(joints).all()),
        "nan_count": int(np.isnan(joints).sum()),
        "inf_count": int(np.isinf(joints).sum()),
    }

    if total_transitions == 0:
        stats.update({
            "jump_count": 0,
            "jump_ratio": 0.0,
            "max_delta_rad": 0.0,
            "p95_delta_rad": 0.0,
            "p99_delta_rad": 0.0,
            "per_joint_max_delta_rad": [0.0] * joint_dim,
            "per_joint_p99_delta_rad": [0.0] * joint_dim,
            "per_joint_jump_count": [0] * joint_dim,
            "per_joint_jump_ratio": [0.0] * joint_dim,
            "top_jumps": [],
        })
        return stats

    deltas = np.diff(joints, axis=0)
    abs_deltas = np.abs(deltas)
    safe_abs_deltas = np.nan_to_num(abs_deltas, nan=np.inf, posinf=np.inf, neginf=np.inf)
    finite_transition = np.isfinite(abs_deltas).all(axis=1)
    max_delta_per_transition = np.max(safe_abs_deltas, axis=1)
    jump_mask = (abs_deltas > float(threshold_rad)).any(axis=1) | ~finite_transition
    per_joint_jump = safe_abs_deltas > float(threshold_rad)
    top_indices = np.argsort(max_delta_per_transition)[::-1][:top_k]
    top_jumps = []
    for index in top_indices:
        top_jumps.append({
            "transition": [int(index), int(index + 1)],
            "joint_index_1based": int(np.argmax(safe_abs_deltas[index]) + 1),
            "max_abs_delta_rad": float(max_delta_per_transition[index]),
            "delta_rad": [float(value) for value in deltas[index]],
        })

    stats.update({
        "jump_count": int(jump_mask.sum()),
        "jump_ratio": float(jump_mask.mean()),
        "max_delta_rad": float(np.max(max_delta_per_transition)),
        "p95_delta_rad": float(np.percentile(max_delta_per_transition, 95)),
        "p99_delta_rad": float(np.percentile(max_delta_per_transition, 99)),
        "mean_delta_rad": float(np.mean(max_delta_per_transition)),
        "per_joint_max_delta_rad": [float(value) for value in np.max(safe_abs_deltas, axis=0)],
        "per_joint_p99_delta_rad": [float(value) for value in np.percentile(safe_abs_deltas, 99, axis=0)],
        "per_joint_jump_count": [int(value) for value in per_joint_jump.sum(axis=0)],
        "per_joint_jump_ratio": [float(value) for value in per_joint_jump.mean(axis=0)],
        "top_jumps": top_jumps,
    })
    return stats


def process_single_folder(folder_path, joint_jump_threshold_rad=DEFAULT_JOINT_JUMP_THRESHOLD_RAD):
    hdf5_path = os.path.join(folder_path, "data.hdf5")
    csv_path = os.path.join(folder_path, "sync_alignment.csv")
    
    if not (os.path.exists(hdf5_path) and os.path.exists(csv_path)):
        return 
    final_stats = {
        "sync_and_temporal": {},
        "robot_state": {},
        "camera_observations": {}
    }

    df_sync = pd.read_csv(csv_path, encoding='utf-8-sig')
    map_values = getattr(df_sync, "map", None)
    if map_values is None:
        map_values = df_sync.applymap
    ts_df = map_values(extract_timestamp).dropna(axis=1, how='all')
    
    main_ts = ts_df.iloc[:, 0].values
    intervals = np.diff(main_ts)
    sync_errors = ts_df.apply(lambda x: x.max() - x.min(), axis=1).values * 1000 # ms

    final_stats["sync_and_temporal"] = {
        "avg_fps": float(1.0 / np.mean(intervals)) if len(intervals) > 0 else 0,
        "jitter_std": float(np.std(intervals)) if len(intervals) > 0 else 0,
        "total_steps": len(df_sync),
        "sync_error_ms": {
            "mean": float(np.mean(sync_errors)),
            "max": float(np.max(sync_errors)),
            "std": float(np.std(sync_errors))
        }
    }

    with h5py.File(hdf5_path, 'r') as f:
        
        if 'eef_pose' in f:
            print("Step 2: 正在统计位姿数据...")
            pose = f['eef_pose'][:]
            final_stats["robot_state"]["eef_pose"] = get_detailed_stats(pose)
            
            pos_diff = np.diff(pose[:, :3], axis=0)
            norms = np.linalg.norm(pos_diff, axis=1)
            final_stats["robot_state"]["action_norm"] = {
                "mean": float(np.mean(norms)),
                "max": float(np.max(norms)),
                "std": float(np.std(norms)),
                "accumulated_dist": float(np.sum(norms))
            }

        if 'joint' in f:
            print("Step 3: 正在统计关节跳变...")
            joint = f['joint'][:]
            final_stats["robot_state"]["joint"] = get_detailed_stats(joint[:, :7])
            final_stats["robot_state"]["joint_jump"] = calculate_joint_jump_stats(
                joint,
                threshold_rad=joint_jump_threshold_rad,
            )

        camera_mapping = {
            "global": "cameraColor/global_camera",
            "left_wrist": "cameraColor/left_wrist_camera",
            "right_wrist": "cameraColor/right_wrist_camera",
        }

        for label, h5_key in camera_mapping.items():
            if h5_key in f:
                obj = f[h5_key]
                
                if obj.ndim == 0: 
                    raw_data_list = [obj[()]]
                else:
                    total_f = len(obj)
                    indices = np.linspace(0, total_f - 1, min(total_f, 200), dtype=int)
                    raw_data_list = [obj[idx] for idx in indices]

                decoded_imgs = []
                sharpness_list = []
                
                for raw_b64 in tqdm(raw_data_list, desc=f"Decoding {label}"):
                    img_rgb = decode_base64_to_rgb(raw_b64)
                    img_float = img_rgb.astype(np.float32) / 255.0
                    decoded_imgs.append(img_float)
                    sharpness_list.append(calculate_sharpness(img_rgb))

                if decoded_imgs:
                    imgs_arr = np.array(decoded_imgs)
                    flat_pixels = imgs_arr.reshape(-1, 3)
                    
                    final_stats["camera_observations"][label] = {
                        "image_sharpness": {
                            "mean": float(np.mean(sharpness_list)),
                            "std": float(np.std(sharpness_list)),
                            "max": float(np.max(sharpness_list)),
                            "min": float(np.min(sharpness_list))
                        },
                        "pixel_values": {
                            "mean": np.mean(flat_pixels, axis=0).tolist(),
                            "std": np.std(flat_pixels, axis=0).tolist(),
                            "min": np.min(flat_pixels, axis=0).tolist(),
                            "max": np.max(flat_pixels, axis=0).tolist(),
                            "p01": np.percentile(flat_pixels, 1, axis=0).tolist(),
                            "p99": np.percentile(flat_pixels, 99, axis=0).tolist()
                        },
                        "resolution": [int(imgs_arr.shape[1]), int(imgs_arr.shape[2])]
                    }

    output_path = os.path.join(os.path.dirname(hdf5_path), 'stats.json')
    with open(output_path, 'w', encoding='utf-8') as jf:
        json.dump(final_stats, jf, indent=4, ensure_ascii=False)
    

def main(root_dir):
    if not os.path.exists(root_dir):
        print(f"错误: 根目录 {root_dir} 不存在")
        return

    # 遍历根目录下的所有一级子目录
    subfolders = [os.path.join(root_dir, d) for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))]
    
    print(f"发现 {len(subfolders)} 个文件夹，开始处理...")
    
    for folder in tqdm(subfolders, desc="Overall Progress"):
        process_single_folder(folder)

if __name__ == "__main__":
    root = '/home/wenji/data_backup/test'
    # 配置路径'
    main(root)
