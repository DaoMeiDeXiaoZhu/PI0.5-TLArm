# datatools

This directory vendors the company data collection and data inspection framework into the TCB PI0.5 pipeline.

For TCB710 + PI0.5, this directory is now the planned main collection path:
use `TL_record.sh` to collect synchronized data into per-episode `data.hdf5`,
then convert those HDF5 files into the current LeRobot v3 joint-target dataset,
then run the LeRobot v3 quality check before training.
The older direct collector `28_collect_spacemouse_eef_delta_30hz_tcb710.py` is
deprecated as the main training collection entry.

Current final path:

```text
direct_camera_topics.py
  -> TL_record.sh
  -> data/hdf5_data/<id-yy-mm-dd>/episode*/data.hdf5
  -> convert_to_lerobot_v3_joint_delta.py
  -> data/lerobot_v3/single_arm_joint_target_state8_smooth_gripper
  -> check_lerobot_v3_joint_delta_quality.py
  -> training
```

## Main files

- `capture_config.yaml`: ROS2 topic capture configuration.
- `capture_data.py`: captures configured ROS2 topics into timestamped images/JSON files.
- `direct_camera_topics.py`: directly opens the fixed top/wrist D435 cameras and publishes ROS image topics.
- `data_sync.py`: aligns captured sensor files by timestamp and writes `sync.txt`.
- `clean_file_new.py`: original datatools cleanup step; trims all sensor `sync.txt` lists to a shared aligned span, writes `sync_alignment.csv`, and removes files not kept by each folder's final `sync.txt`.
- `data_to_hdf5.py`: converts captured data folders to `data.hdf5`.
- `data_to_hdf5_teleop.py`: teleop-oriented HDF5 conversion, kept on the original datatools file-order/min-length logic with TCB710 camera names.
- `data_process.py`: writes per-episode `stats.json` diagnostics from `data.hdf5` and `sync_alignment.csv`.
- `datatool_hdf5.py`: prints HDF5 structure/data and can play base64-encoded video entries.
- `convert_to_lerobot_v3_joint_delta.py`: main training converter from `episode*/data.hdf5`; writes LeRobot v3 with state=`7 current joints + current gripper opening` and action=`7 next-frame joint targets + next gripper opening`.
- `check_lerobot_v3_joint_delta_quality.py`: checks converted LeRobot v3 data quality before training.
- `convert_to_lerobot_v3.py`: legacy EEF-delta converter kept for compatibility/reference.
- `TL_record.sh`: interactive collection script using this directory's tools.
- `open_sensor_gripper.launch.py`: ROS2 launch file for the original sensor/gripper stack.

## Example commands

Run collection and conversion with these commands.

Terminal 1, keep camera topics running:

```bash
cd /home/ubuntu/lz/tcb_pi05_pipeline/src/tcb_pi05/pipeline/datatools
python3 direct_camera_topics.py
```

Terminal 2, collect, convert, then check:

```bash
cd /home/ubuntu/lz/tcb_pi05_pipeline/src/tcb_pi05/pipeline/datatools
./TL_record.sh
python3 convert_to_lerobot_v3_joint_delta.py --dataset-dir /home/ubuntu/lz/tcb_pi05_pipeline/data/hdf5_data/<id-yy-mm-dd> --dry-run
python3 convert_to_lerobot_v3_joint_delta.py --dataset-dir /home/ubuntu/lz/tcb_pi05_pipeline/data/hdf5_data/<id-yy-mm-dd>
cd /home/ubuntu/lz/tcb_pi05_pipeline
python3 src/tcb_pi05/pipeline/datatools/check_lerobot_v3_joint_delta_quality.py
```

Use `--dry-run` first to count `written`, `unsafe`, and `dropped` transitions without writing the LeRobot dataset. Omitting `--episode-index` converts every `episode*/data.hdf5` under the selected collection directory. The default unsafe action policy is `keep`, so action joints are the exact next-frame measured joints. Use `--unsafe-action-policy clip` only when you want to limit large target-current spans instead of writing them. If you only have arm/gripper data and need image placeholders, add `--allow-missing-images`.

Default output dataset:

```text
/home/ubuntu/lz/tcb_pi05_pipeline/data/lerobot_v3/single_arm_joint_target_state8_smooth_gripper
```

Training data contract:

```text
observation.state = [joint_1_rad, ..., joint_7_rad, smoothed_gripper_opening_0_to_1]
action            = [target_joint_1_rad, ..., target_joint_7_rad, next_smoothed_gripper_opening_0_to_1]
```

Important defaults:

- `--max-joint-delta-rad 0.08`
- `--unsafe-action-policy keep`
- `--gripper-closed-raw 3.0`
- `--gripper-open-raw 1000.0`
- `--gripper-median-window 5`
- `--gripper-max-step-raw 80.0`
- `--gripper-lowpass-alpha 0.35`

The quality check should report video frame totals matching data frames, `state/action joint target continuity max error: 0`, and `state/action gripper continuity max error: 0`. With default `keep`, `action over limit after conversion` can be nonzero if the source HDF5 contains jumpy joint transitions; with `clip`, it should be `0`.

## TCB710 topics

`capture_config.yaml` currently records these project topics:

- `/joint_states_single`
- `/fd_robot/arm_pose_single_left`
- `/teleop/joint_targets_single_left`
- `/rollout/cartesian_delta_action_raw`
- `/fd_robot/manipulator/current_opening_single`
- `/top_camera/color/image_raw`
- `/wrist_camera/color/image_raw`

The recommended camera topic publisher is:

```bash
python3 direct_camera_topics.py
```

It opens the fixed camera serials directly and publishes:

```text
/top_camera/color/image_raw
/wrist_camera/color/image_raw
```

The fallback ROS launch path is:

```bash
ros2 launch /home/ubuntu/lz/tcb_pi05_pipeline/src/tcb_pi05/pipeline/camera_launch.py
```

Use `convert_to_lerobot_v3_joint_delta.py` as the training-data output path from
HDF5. It reads `joint`, `cameraColor/top_camera`, and
`cameraColor/wrist_camera`, and does not delete or modify existing `data.hdf5`
files. The HDF5 tools remain useful for compatibility checks and diagnostics.
After conversion, run `check_lerobot_v3_joint_delta_quality.py` before training.
See `DATATOOLS_功能介绍.md` and `TCB710_ADAPTATION.md` for the current TCB710 compatibility note.
