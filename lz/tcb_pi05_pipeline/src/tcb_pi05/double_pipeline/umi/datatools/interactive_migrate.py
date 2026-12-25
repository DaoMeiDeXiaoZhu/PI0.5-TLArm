#!/usr/bin/env python3
"""
交互式数据迁移脚本

遍历源目录中每个 episode，展示末端位姿跳变分析 + 3D 轨迹，
按 p 键迁移到目标路径，按 m 键跳过。
迁移逻辑与 fix_data.py 保持一致（插值修复跳变 + 键名重映射）。
"""

import numpy as np
import h5py
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from mpl_toolkits.mplot3d import Axes3D
from scipy.spatial.transform import Rotation as R
from scipy.signal import savgol_filter
from pathlib import Path
import shutil

POSE_KEY = 'eef_pose'
POS_THRESHOLD = 0.05
ROT_THRESHOLD = 0.2
SMOOTH = False


# ── 与 fix_data.py 完全一致的修复逻辑 ─────────────────────────────────────

def repair_pose_data(data, pos_threshold=POS_THRESHOLD, rot_threshold=ROT_THRESHOLD, smooth=SMOOTH):
    repaired_data = data.copy()
    n_frames = len(data)

    pos = repaired_data[:, :3]
    rot_part = repaired_data[:, 3:6]

    for i in range(1, n_frames - 1):
        dist_prev = np.linalg.norm(pos[i] - pos[i - 1])
        if dist_prev > pos_threshold:
            dist_back = np.linalg.norm(pos[i + 1] - pos[i - 1])
            if dist_back < pos_threshold:
                pos[i] = (pos[i - 1] + pos[i + 1]) / 2.0

    is_euler = (rot_part.shape[1] == 3)
    if is_euler:
        quats = R.from_euler('xyz', rot_part).as_quat()
    else:
        quats = rot_part.copy()

    for i in range(1, len(quats)):
        if np.dot(quats[i], quats[i - 1]) < 0:
            quats[i] = -quats[i]

    for i in range(1, n_frames - 1):
        dot = np.abs(np.clip(np.dot(quats[i], quats[i - 1]), -1.0, 1.0))
        if 2 * np.arccos(dot) > rot_threshold:
            dot_back = np.abs(np.clip(np.dot(quats[i + 1], quats[i - 1]), -1.0, 1.0))
            if 2 * np.arccos(dot_back) < rot_threshold:
                quats[i] = (quats[i - 1] + quats[i + 1]) / 2.0
                quats[i] /= np.linalg.norm(quats[i])

    if is_euler:
        fixed_rot = np.unwrap(R.from_quat(quats).as_euler('xyz'), axis=0)
        repaired_data[:, 3:6] = fixed_rot
    else:
        repaired_data[:, 3:] = quats

    if smooth:
        for i in range(repaired_data.shape[1]):
            repaired_data[:, i] = savgol_filter(repaired_data[:, i], 7, 2)

    return repaired_data


def migrate_episode(input_path, output_path, pose_key, smooth=SMOOTH):
    """将单个 episode 迁移到目标路径（修复跳变后写入）。"""
    try:
        with h5py.File(input_path, 'r') as f_in:
            if pose_key not in f_in:
                print(f"错误: 找不到 {pose_key}")
                return None

            raw_data = f_in[pose_key][()]
            fixed_data = repair_pose_data(raw_data, smooth=smooth)

            subfolder_order = len(list(output_path.iterdir()))
            target_subfolder = output_path / f"episode{subfolder_order}"
            target_subfolder.mkdir(parents=True, exist_ok=True)

            with h5py.File(target_subfolder / "data.hdf5", 'w') as f_out:
                for key in f_in.keys():
                    out_key = "cameraColor/pikaDepthCamera" if key == "cameraColor/pikaFisheyeCamera_l" else key
                    out_key = "cameraColor/pikaFisheyeCamera" if key == "cameraColor/pikaDepthCamera_l" else key
                    out_key = "cameraColor/pikaCenterCamera" if key == "cameraColor/435CenterCamera" else key
                    if key == pose_key:
                        f_out.create_dataset(key, data=fixed_data, compression=f_in[key].compression)
                    else:
                        f_in.copy(key, f_out, name=out_key)
                    for attr_name, attr_value in f_in[key].attrs.items():
                        f_out[out_key].attrs[attr_name] = attr_value
                for attr_name, attr_value in f_in.attrs.items():
                    f_out.attrs[attr_name] = attr_value

        sync_csv = input_path.parent / 'sync_alignment.csv'
        if sync_csv.exists():
            shutil.copy2(str(sync_csv), str(target_subfolder / 'sync_alignment.csv'))

        return target_subfolder.name
    except Exception as e:
        print(f"迁移时出错: {e}")
        return None


# ── 可视化 + 交互 ─────────────────────────────────────────────────────────

def _compute_deltas(data, pos_threshold, rot_threshold):
    pos = data[:, :3]
    rot = data[:, 3:6]

    pos_diffs = np.linalg.norm(np.diff(pos, axis=0), axis=1)

    if rot.shape[1] == 3:
        rot_diffs = np.linalg.norm(np.diff(np.unwrap(rot, axis=0), axis=0), axis=1)
    elif rot.shape[1] == 4:
        rot_diffs = []
        for i in range(len(rot) - 1):
            dot = np.abs(np.clip(np.dot(rot[i], rot[i + 1]), 0.0, 1.0))
            rot_diffs.append(2 * np.arccos(dot))
        rot_diffs = np.array(rot_diffs)
    else:
        rot_diffs = np.linalg.norm(np.diff(rot, axis=0), axis=1)

    return pos_diffs, rot_diffs


def inspect_and_decide(hdf5_path, episode_label,
                        pose_key=POSE_KEY,
                        pos_threshold=POS_THRESHOLD,
                        rot_threshold=ROT_THRESHOLD):
    """
    展示末端位姿跳变分析图和 3D 轨迹。
    按 p 返回 True（迁移），按 m 返回 False（跳过）。
    """
    try:
        with h5py.File(hdf5_path, 'r') as f:
            if pose_key not in f:
                print(f"错误: 找不到键名 {pose_key}")
                return False
            data = f[pose_key][()]
    except Exception as e:
        print(f"读取文件失败: {e}")
        return False

    if data.ndim != 2:
        print(f"数据维度异常: {data.shape}，预期为 (帧数, 维度)")
        return False

    pos = data[:, :3]
    pos_diffs, rot_diffs = _compute_deltas(data, pos_threshold, rot_threshold)

    pos_jumps = np.where(pos_diffs > pos_threshold)[0]
    rot_jumps = np.where(rot_diffs > rot_threshold)[0]

    # 打印检测报告
    print(f"\n--- 检测报告: {episode_label} / {pose_key} ---")
    print(f"总帧数: {len(data)}")
    if len(pos_jumps) > 0:
        print(f"⚠️  发现 {len(pos_jumps)} 处【位置】跳变:")
        for idx in pos_jumps:
            print(f"    帧 {idx} -> {idx+1}: 距离 = {pos_diffs[idx]:.4f} m")
    else:
        print("✅ 位置数据平滑")
    if len(rot_jumps) > 0:
        print(f"⚠️  发现 {len(rot_jumps)} 处【旋转】跳变:")
        for idx in rot_jumps:
            print(f"    帧 {idx} -> {idx+1}: 弧度差 = {rot_diffs[idx]:.4f} rad")
    else:
        print("✅ 旋转数据平滑")

    # 构建组合图：左侧 3D 轨迹，右侧上/下 位置/旋转 delta
    fig = plt.figure(figsize=(18, 8))
    fig.suptitle(
        f"{episode_label}  —  {hdf5_path}\n"
        f"按 [p] 迁移数据  /  按 [m] 跳过",
        fontsize=11
    )

    gs = GridSpec(2, 2, figure=fig, width_ratios=[1, 1.2])

    # 3D 轨迹（左侧，跨两行）
    ax3d = fig.add_subplot(gs[:, 0], projection='3d')
    ax3d.plot(pos[:, 0], pos[:, 1], pos[:, 2], color='black', alpha=0.5, label='Trajectory')
    ax3d.scatter(pos[0, 0], pos[0, 1], pos[0, 2], color='green', s=100, label='Start')
    ax3d.scatter(pos[-1, 0], pos[-1, 1], pos[-1, 2], color='red', s=100, label='End')
    ax3d.set_xlabel('X (m)')
    ax3d.set_ylabel('Y (m)')
    ax3d.set_zlabel('Z (m)')
    ax3d.set_title('End-Effector Trajectory')
    ax3d.legend()
    max_r = np.array([
        np.ptp(pos[:, 0]),
        np.ptp(pos[:, 1]),
        np.ptp(pos[:, 2]),
    ]).max() / 2.0 + 1e-6
    ax3d.set_xlim(pos[:, 0].mean() - max_r, pos[:, 0].mean() + max_r)
    ax3d.set_ylim(pos[:, 1].mean() - max_r, pos[:, 1].mean() + max_r)
    ax3d.set_zlim(pos[:, 2].mean() - max_r, pos[:, 2].mean() + max_r)

    # 位置 delta（右上）
    ax_pos = fig.add_subplot(gs[0, 1])
    ax_pos.plot(pos_diffs, label='Position Delta', color='steelblue')
    ax_pos.axhline(y=pos_threshold, color='red', linestyle='--', label=f'Threshold ({pos_threshold} m)')
    if len(pos_jumps) > 0:
        ax_pos.scatter(pos_jumps, pos_diffs[pos_jumps], color='red', zorder=5, label='Jump')
    ax_pos.set_title('Position Changes Between Frames')
    ax_pos.set_ylabel('Distance (m)')
    ax_pos.set_xlabel('Frame Index')
    ax_pos.legend(fontsize=8)
    ax_pos.grid(True, alpha=0.3)

    # 旋转 delta（右下）
    ax_rot = fig.add_subplot(gs[1, 1])
    ax_rot.plot(rot_diffs, label='Rotation Delta', color='orange')
    ax_rot.axhline(y=rot_threshold, color='red', linestyle='--', label=f'Threshold ({rot_threshold} rad)')
    if len(rot_jumps) > 0:
        ax_rot.scatter(rot_jumps, rot_diffs[rot_jumps], color='red', zorder=5, label='Jump')
    ax_rot.set_title('Rotation Changes Between Frames')
    ax_rot.set_ylabel('Angle (rad)')
    ax_rot.set_xlabel('Frame Index')
    ax_rot.legend(fontsize=8)
    ax_rot.grid(True, alpha=0.3)

    plt.tight_layout()

    result = [None]

    def on_key(event):
        if event.key == 'p':
            result[0] = True
            plt.close(fig)
        elif event.key == 'm':
            result[0] = False
            plt.close(fig)

    fig.canvas.mpl_connect('key_press_event', on_key)
    plt.show(block=True)

    if result[0] is None:
        # 窗口被直接关闭，视为跳过
        print("窗口已关闭，视为跳过")
        return False
    return result[0]


# ── 主流程 ────────────────────────────────────────────────────────────────

def main(root_dir, output_dir, pose_key=POSE_KEY, smooth=SMOOTH,
         pos_threshold=POS_THRESHOLD, rot_threshold=ROT_THRESHOLD):
    root_dir = Path(root_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    subfolders = sorted([s for s in root_dir.iterdir() if s.is_dir()])
    total = len(subfolders)
    migrated = 0
    skipped = 0
    first_episode = None

    print(f"源目录: {root_dir}  ({total} 个子文件夹)")
    print(f"目标目录: {output_dir}")
    print("操作提示: 图窗中按 [p] 迁移，按 [m] 跳过\n")

    for i, subfolder in enumerate(subfolders):
        hdf5_file = subfolder / "data.hdf5"
        if not hdf5_file.exists():
            print(f"[{i+1}/{total}] 跳过 {subfolder.name}: 未找到 data.hdf5")
            continue

        print(f"[{i+1}/{total}] 正在检查: {subfolder.name}")
        should_migrate = inspect_and_decide(
            hdf5_file, subfolder.name,
            pose_key=pose_key,
            pos_threshold=pos_threshold,
            rot_threshold=rot_threshold,
        )

        if should_migrate:
            name = migrate_episode(hdf5_file, output_dir, pose_key, smooth=smooth)
            if name:
                print(f"✅ 已迁移到 {output_dir / name}")
                if first_episode is None:
                    first_episode = name
                last_episode = name
                migrated += 1
            else:
                print("❌ 迁移失败")
        else:
            print(f"⏭️  已跳过 {subfolder.name}")
            skipped += 1

    print(f"\n=== 完成 ===")
    print(f"迁移: {migrated} 条  |  跳过: {skipped} 条")
    if migrated > 0:
        print(f"目标路径生成: {first_episode} ~ {last_episode}")


if __name__ == '__main__':
    root_dir = Path('/home/ubuntu/lz/tcb_pi05_pipeline/src/tcb_pi05/double_pipeline/umi/pika_data/0-26-07-10')
    output_dir = Path('/home/ubuntu/lz/tcb_pi05_pipeline/src/tcb_pi05/double_pipeline/umi/output')
    main(root_dir, output_dir, smooth=True)
