"""把一个已转换好的 LeRobot v3 数据集(action=绝对next-frame pose)后处理成
action=t->t+1相对delta(SE(3)合成,非四元数直接相减), 并统一替换prompt文本。

用法: python3 rebase_to_delta_action.py <src_root> <src_repo_id> <dst_root> <dst_repo_id> "<new_task_text>"

正确性: state/action原本都是绝对pose, 对每一帧: T_curr=state, T_next=action(已经就是下一帧绝对pose,
不需要真的去读下一行) -> T_delta = inv(T_curr) @ T_next, gripper列(7,15)保持action里原有的绝对值不变。
跟convert_to_lerobot_v3_eef_quaternion_2.py里get_delta_action_arm用的是同一套数学。
"""
import os
import sys
import glob
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

# 本地版：路径不写死，换机器用 PIPELINE_LEROBOT_SRC 环境变量指定（pi05_wizard.py 会自动设置）
LEROBOT_SRC = os.environ.get("PIPELINE_LEROBOT_SRC", os.path.expanduser("~/lz/tcb_pi05_pipeline/code/lerobot/src"))
sys.path.insert(0, LEROBOT_SRC)
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.dataset_tools import modify_features, modify_tasks


def get_transform_matrix(xyz, q_wxyz):
    T = np.eye(4)
    T[:3, 3] = xyz
    q_xyzw = np.array([q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]])
    T[:3, :3] = Rotation.from_quat(q_xyzw).as_matrix()
    return T


def delta_arm(state_arm7, action_arm7):
    """state_arm7/action_arm7: [x,y,z,qw,qx,qy,qz] 各7维绝对pose -> 7维delta [dx,dy,dz,qw,qx,qy,qz]"""
    T_curr = get_transform_matrix(state_arm7[0:3], state_arm7[3:7])
    T_next = get_transform_matrix(action_arm7[0:3], action_arm7[3:7])
    T_delta = np.linalg.inv(T_curr) @ T_next
    pos = T_delta[:3, 3]
    quat_xyzw = Rotation.from_matrix(T_delta[:3, :3]).as_quat()
    quat_wxyz = quat_xyzw[[3, 0, 1, 2]]
    if quat_wxyz[0] < 0.0:
        quat_wxyz = -quat_wxyz
    return np.concatenate([pos, quat_wxyz])


def build_delta_array(src_root: str) -> np.ndarray:
    """按跟_copy_data_with_feature_changes完全一致的顺序(sorted glob), 逐帧算出新的16维delta action。

    返回 dtype=object 的一维数组, 每个元素是一个(16,)float32数组 -- 匹配LeRobot parquet里
    "action"列本来的存储方式(每个cell一整条数组, 不是16个独立的标量列), 不能直接传shape(N,16)
    的普通ndarray, _copy_data_with_feature_changes按pandas列赋值会因为2D shape报错。
    """
    parquet_files = sorted(glob.glob(src_root.rstrip("/") + "/data/*/*.parquet"))
    if not parquet_files:
        raise RuntimeError(f"no parquet files under {src_root}/data")
    rows: list[np.ndarray] = []
    for f in parquet_files:
        df = pd.read_parquet(f, columns=["observation.state", "action"])
        state = np.stack(df["observation.state"].to_numpy())
        action = np.stack(df["action"].to_numpy())
        n = len(df)
        for i in range(n):
            left = delta_arm(state[i, 0:7], action[i, 0:7])
            right = delta_arm(state[i, 8:15], action[i, 8:15])
            row = np.empty(16, dtype=np.float32)
            row[0:7] = left
            row[7] = action[i, 7]
            row[8:15] = right
            row[15] = action[i, 15]
            rows.append(row)
    out = np.empty(len(rows), dtype=object)
    for i, row in enumerate(rows):
        out[i] = row
    return out


def main():
    src_root, src_repo_id, dst_root, dst_repo_id, new_task = sys.argv[1:6]

    print("computing delta action array from source dataset (state+existing absolute action)...")
    delta_array = build_delta_array(src_root)
    pos_norms = np.array([np.linalg.norm(row[0:3]) for row in delta_array])
    print(f"delta array shape={delta_array.shape}, "
          f"pos_norm mean={pos_norms.mean():.5f} max={pos_norms.max():.5f}")

    src_dataset = LeRobotDataset(src_repo_id, root=src_root)
    action_feature_info = dict(src_dataset.meta.features["action"])

    # modify_features rejects add+remove of the SAME feature name in one call (its validation
    # checks "already exists" before the remove is applied), so go through a temp name first.
    stage_root = dst_root.rstrip("/") + "__stage_tmp"
    stage_repo_id = dst_repo_id + "_stage_tmp"
    print("stage 1/2: remove old absolute 'action', add 'action_delta_tmp'...")
    stage_dataset = modify_features(
        src_dataset,
        add_features={"action_delta_tmp": (delta_array, action_feature_info)},
        remove_features=["action"],
        output_dir=stage_root,
        repo_id=stage_repo_id,
    )

    print("stage 2/2: rename 'action_delta_tmp' -> 'action'...")
    # stage_dataset's data/ tree is a 1:1 chunk/file-preserving copy of src_root's, produced by
    # the exact same sorted-glob iteration order, so the in-memory delta_array (built from
    # src_root in that same order) still lines up row-for-row -- no need to re-read from parquet.
    new_dataset = modify_features(
        stage_dataset,
        add_features={"action": (delta_array, action_feature_info)},
        remove_features=["action_delta_tmp"],
        output_dir=dst_root,
        repo_id=dst_repo_id,
    )
    print(f"modify_features done -> {dst_root}")

    print(f"setting task text to: {new_task!r}")
    modify_tasks(new_dataset, new_task=new_task)
    print("modify_tasks done")


if __name__ == "__main__":
    main()
