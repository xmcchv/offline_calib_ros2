"""一键流水线：抽取 -> 全自动标定 -> 重投影校验（ROS2 版）。

用法：
    python run_all.py                 # 用已抽取的数据标定
    python run_all.py --extract       # 先从 rosbag2 重新抽取
    python run_all.py --no-gui        # 只做标定+2D校验，不开 Open3D 窗口
"""
import argparse
import glob
import os

import numpy as np

import config as CFG
from calibration_pipeline import resolve_bags, run_calibration, generate_overlays
from validate import evaluate
from validate_open3d import build_geometries, show

np.set_printoptions(suppress=True, precision=4)


def main():
    ap = argparse.ArgumentParser(description="ROS2 离线标定一键流水线")
    ap.add_argument("--extract", action="store_true", help="先从 rosbag2 抽取数据")
    ap.add_argument("--no-gui", action="store_true", help="不开 Open3D 窗口")
    args = ap.parse_args()

    bags = resolve_bags()
    if args.extract:
        from bag_extract import process_bag
        # 抽取时从原始 rosbag 目录扫描，不依赖抽取产物或硬编码 BAGS
        raw = sorted(os.path.basename(os.path.dirname(p))
                     for p in glob.glob(f"{CFG.BAG_ROOT}/*/*.db3"))
        for b in (raw or bags):
            process_bag(b, allow_auto_topic=True)
        bags = resolve_bags()

    print(f"标定场景 {len(bags)} 个（来自人工 ROI 库 / 抽取产物）")
    print("\n########## 全自动标定 ##########")
    result = run_calibration(bags, log_cb=print, save=True)

    print("\n########## 重投影校验 ##########")
    generate_overlays(result, log_cb=print)
    if not args.no_gui:
        for item in evaluate(result):
            geoms, colorizer = build_geometries(item, result)
            show(geoms, item["bag"], colorizer=colorizer)


if __name__ == "__main__":
    main()
