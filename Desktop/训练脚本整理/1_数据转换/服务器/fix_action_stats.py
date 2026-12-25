"""modify_features/add_features 不会给新/改动过的feature重新算stats(只是把源数据集里
同名feature的旧stats原样带过去, 新feature名字对不上就直接漏掉)。这个脚本用LeRobot官方的
compute_episode_stats(不是自己手搓数学)把"action"这一列的stats重新算一遍, 写回meta/stats.json。

用法: python3 fix_action_stats.py <dataset_root>
"""
import sys
import glob
import json
import numpy as np
import pandas as pd

sys.path.insert(0, "/data2/umi/src")
from lerobot.datasets.compute_stats import compute_episode_stats


def main():
    root = sys.argv[1].rstrip("/")
    parquet_files = sorted(glob.glob(root + "/data/*/*.parquet"))
    if not parquet_files:
        raise RuntimeError(f"no parquet files under {root}/data")

    print(f"reading action column from {len(parquet_files)} parquet file(s)...")
    action_rows = []
    for f in parquet_files:
        df = pd.read_parquet(f, columns=["action"])
        action_rows.append(np.stack(df["action"].to_numpy()))
    action_array = np.concatenate(action_rows, axis=0).astype(np.float32)
    print(f"action_array shape={action_array.shape}")

    features = {"action": {"dtype": "float32", "shape": [action_array.shape[1]], "names": None}}
    stats = compute_episode_stats({"action": action_array}, features)["action"]

    stats_path = root + "/meta/stats.json"
    doc = json.load(open(stats_path))
    doc["action"] = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in stats.items()}
    json.dump(doc, open(stats_path, "w"), indent=2)
    print(f"patched {stats_path} with freshly computed 'action' stats")
    print("mean:", doc["action"]["mean"])
    print("std:", doc["action"]["std"])


if __name__ == "__main__":
    main()
