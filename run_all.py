"""一键流水线：抽取 -> 全自动标定 -> 重投影校验（ROS2 版）。

用法：
    python run_all.py                 # 用已抽取的数据标定
    python run_all.py --extract       # 先从 rosbag2 重新抽取
    python run_all.py --no-gui        # 只做标定+2D校验，不开 Open3D 窗口
"""
import argparse
import json
import os

import numpy as np

from config import BAGS, OUT_DIR, CALIB_JSON
from auto_config import auto_calibrate
from validate import evaluate, draw_overlay, load_result
from validate_open3d import build_geometries, show

np.set_printoptions(suppress=True, precision=4)


def main():
    ap = argparse.ArgumentParser(description="ROS2 离线标定一键流水线")
    ap.add_argument("--extract", action="store_true", help="先从 rosbag2 抽取数据")
    ap.add_argument("--no-gui", action="store_true", help="不开 Open3D 窗口")
    args = ap.parse_args()

    if args.extract:
        from bag_extract import process_bag
        for b in BAGS:
            process_bag(b, allow_auto_topic=True)

    print("\n########## 全自动标定 ##########")
    result = auto_calibrate(BAGS, verbose=True)
    out = CALIB_JSON
    json.dump(result, open(out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(f"\nSaved: {out}")

    print("\n########## 重投影校验 ##########")
    evals = evaluate(result)
    T = np.array(result["T_cam_lidar"], float)
    K = np.array(result["K"], float)
    D = np.array(result.get("D", [0, 0, 0, 0, 0]), float)
    from config import DATA_DIR
    for item in evals:
        cp = f"{DATA_DIR}/{item['bag']}_cloud.npy"
        op = os.path.join(OUT_DIR, f"overlay_{item['bag']}.png")
        n = draw_overlay(item, T, K, D, cp, op)
        print(f"  overlay {item['bag'][-14:]}: {n} pts -> {os.path.basename(op)}")
        if not args.no_gui:
            geoms, colorizer = build_geometries(item, result)
            show(geoms, item["bag"], colorizer=colorizer)


if __name__ == "__main__":
    main()
