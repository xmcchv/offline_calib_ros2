#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""棋盘格图像采集：实时话题 / rosbag2 / 图片文件夹 三选一。

- topic：用 rclpy + cv_bridge 订阅相机图像话题，cv2.imshow 实时预览并自动挑图；
- bag  ：从 rosbag2 读取图像帧（rosbags，无需 ROS2 运行时）；
- folder：从已有图片文件夹读取。

三种来源共用同一套角点检测、角度筛选与保存逻辑，结果写入
data/calib_imgs/calib_NNN.png 和 data/calib_marked/mark_NNN.png，
并生成 data/calib_imgs/collection_info.json 记录本次采集参数。

示例：
  # 实时采集（需先 source ROS2 环境）
  python scripts/collect_calib_img.py --source topic --image-topic /business_vis_image_raw --max-images 30
  # 从 bag 采集
  python scripts/collect_calib_img.py --source bag --bag rosbag2_2026_11_17-17_28_52
  # 从文件夹采集
  python scripts/collect_calib_img.py --source folder --folder data/calib_imgs_in
"""
import argparse
import glob
import json
import math
import os
import re
import sys
import time

import cv2
import numpy as np

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import config as CFG
import chessboard_calib as CB

SAVE_DIR = os.path.join(_HERE, "data", "calib_imgs")
MARK_DIR = os.path.join(_HERE, "data", "calib_marked")
WINDOW = "chessboard_view"

_CB_FLAGS = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
_CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)


def build_parser():
    p = argparse.ArgumentParser(description="棋盘格图像采集（话题 / bag / 文件夹）")
    p.add_argument("--source", choices=("topic", "bag", "folder"), default="topic",
                   help="采集来源：实时话题 / rosbag2 / 图片文件夹（默认 topic）")
    p.add_argument("--image-topic", default=None,
                   help=f"图像话题名（默认取 config 的 {CFG.IMG_TOPIC}）")
    p.add_argument("--bag", default=None,
                   help="source=bag：bag 名（相对 bag-root）或绝对路径")
    p.add_argument("--bag-root", default=None, help="bag 根目录")
    p.add_argument("--folder", default=None, help="source=folder：图片文件夹路径")

    p.add_argument("--cols", type=int, default=CB.DEFAULT_PATTERN[0],
                   help="棋盘格内角点列数（默认 7）")
    p.add_argument("--rows", type=int, default=CB.DEFAULT_PATTERN[1],
                   help="棋盘格内角点行数（默认 4）")
    p.add_argument("--max-images", type=int, default=30,
                   help="最多保存多少张合格图像（默认 30）")
    p.add_argument("--min-interval", type=float, default=None,
                   help="最短保存间隔秒（topic 默认 1.0，bag/folder 默认 0）")
    p.add_argument("--min-valid-ratio", type=float, default=0.95,
                   help="检出角点占理论总数的比例下限")
    p.add_argument("--min-box-ratio", type=float, default=0.2,
                   help="棋盘框占图像宽/高的比例下限，过滤远处小目标")

    p.add_argument("--no-window", action="store_true",
                   help="不弹出 OpenCV 预览窗口（后台运行）")
    p.add_argument("--delay-ms", type=int, default=120,
                   help="bag/folder 模式每帧显示时长（毫秒）")
    p.add_argument("--overwrite", action="store_true",
                   help="从 calib_000.png 开始覆盖；默认接着已有编号往后存")
    return p


def _next_index(overwrite):
    if overwrite:
        return 0
    files = glob.glob(os.path.join(SAVE_DIR, "calib_*.png"))
    idx = []
    for f in files:
        m = re.fullmatch(r"calib_(\d+)\.png", os.path.basename(f))
        if m:
            idx.append(int(m.group(1)))
    return max(idx) + 1 if idx else 0


def detect_chessboard(bgr, pattern, min_valid_ratio, min_box_ratio):
    """返回 (corners_sub, angle, info)；不合格时 corners_sub/angle 为 None。"""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    ret, corners = cv2.findChessboardCorners(gray, pattern, _CB_FLAGS)
    if not ret:
        return None, None, "No chessboard"
    total = pattern[0] * pattern[1]
    if len(corners) / total < min_valid_ratio:
        return None, None, f"Incomplete corners {len(corners)}/{total}"
    refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), _CRITERIA)
    pts = refined.reshape(-1, 2)  # 兼容 OpenCV 返回 (N,2) 或 (N,1,2)
    xmin, ymin = np.min(pts, axis=0)
    xmax, ymax = np.max(pts, axis=0)
    h, w = gray.shape
    if (xmax - xmin) / w < min_box_ratio or (ymax - ymin) / h < min_box_ratio:
        return None, None, "Too small"
    p0, p1 = pts[0], pts[pattern[0] - 1]
    angle = math.degrees(math.atan2(p1[1] - p0[1], p1[0] - p0[0]))
    cs = pts.reshape(-1, 1, 2)
    return cs, angle, f"Angle:{angle:.1f} deg"


class Collector:
    def __init__(self, args, source_desc, interval):
        os.makedirs(SAVE_DIR, exist_ok=True)
        os.makedirs(MARK_DIR, exist_ok=True)
        self.args = args
        self.source_desc = source_desc
        self.interval = interval
        self.start = _next_index(args.overwrite)
        self.count = self.start
        self.angles = []
        self.last_save = 0.0
        self.saved = []

    def saved_count(self):
        return self.count - self.start

    def reached_max(self):
        return self.args.max_images > 0 and self.saved_count() >= self.args.max_images

    def can_save(self, now):
        return not self.reached_max() and (now - self.last_save >= self.interval)

    def tip(self):
        if len(self.angles) < 2:
            return "collecting..."
        a = np.asarray(self.angles)
        spread = float(a.max() - a.min())
        std = float(a.std())
        return "GOOD DIST" if std >= 8 else f"SINGLE ANGLE (spread {spread:.0f} deg)"

    def save(self, bgr, corners, angle, now):
        self.count += 1
        self.angles.append(float(angle))
        self.last_save = now
        name = f"calib_{self.count:03d}.png"
        cv2.imwrite(os.path.join(SAVE_DIR, name), bgr)
        mark = bgr.copy()
        cv2.drawChessboardCorners(mark, (self.args.cols, self.args.rows), corners, True)
        cv2.imwrite(os.path.join(MARK_DIR, f"mark_{self.count:03d}.png"), mark)
        self.saved.append(dict(file=name, angle=round(float(angle), 2)))
        print(f"[collect] {name}  angle={angle:.1f} deg  ({self.saved_count()}/{self.args.max_images})")

    def show(self, bgr, corners, info, delay_ms=None):
        if self.args.no_window:
            return 0
        img = bgr.copy()
        if corners is not None:
            cv2.drawChessboardCorners(img, (self.args.cols, self.args.rows), corners, True)
        text = f"Collected:{self.saved_count()} | {info} | {self.tip()}"
        cv2.putText(img, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.imshow(WINDOW, img)
        d = self.args.delay_ms if delay_ms is None else delay_ms
        return cv2.waitKey(0 if d < 0 else d)

    def write_manifest(self):
        data = dict(
            source=self.source_desc,
            pattern=[self.args.cols, self.args.rows],
            max_images=self.args.max_images,
            min_interval=self.interval,
            min_valid_ratio=self.args.min_valid_ratio,
            min_box_ratio=self.args.min_box_ratio,
            count=self.saved_count(),
            angles=self.angles,
            files=self.saved,
        )
        with open(os.path.join(SAVE_DIR, "collection_info.json"), "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        print(f"[collect] 完成，共 {self.saved_count()} 张，清单: {os.path.join(SAVE_DIR, 'collection_info.json')}")


def run_topic(args, col, pattern, image_topic):
    try:
        import rclpy
        from rclpy.node import Node
        from rclpy.qos import QoSHistoryPolicy, QoSProfile, QoSReliabilityPolicy
        from cv_bridge import CvBridge
        from sensor_msgs.msg import Image
    except ImportError as e:
        raise SystemExit(
            "实时话题模式需要 ROS2 环境（rclpy / sensor_msgs / cv_bridge），"
            "请先 source /opt/ros/<distro>/setup.bash；当前错误: " + str(e))

    class ImgNode(Node):
        def __init__(self):
            super().__init__("calib_img_collector")
            self.bridge = CvBridge()
            self.latest = None
            qos = QoSProfile(reliability=QoSReliabilityPolicy.BEST_EFFORT,
                             history=QoSHistoryPolicy.KEEP_LAST, depth=5)
            self.sub = self.create_subscription(Image, image_topic, self.cb, qos)

        def cb(self, msg):
            try:
                rgb = self.bridge.imgmsg_to_cv2(msg, desired_encoding="rgb8")
                self.latest = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            except Exception as e:
                self.get_logger().error(f"cv_bridge decode error: {e}")

    rclpy.init()
    node = ImgNode()
    print(f"[collect] 实时订阅话题: {image_topic}")
    try:
        while rclpy.ok() and not col.reached_max():
            rclpy.spin_once(node, timeout_sec=0.01)
            bgr = node.latest
            if bgr is None:
                continue
            now = time.time()
            cs, angle, desc = detect_chessboard(bgr, pattern,
                                                args.min_valid_ratio, args.min_box_ratio)
            info = desc
            if cs is not None and col.can_save(now):
                col.save(bgr, cs, angle, now)
                info = f"Angle:{angle:.1f} deg"
            key = col.show(bgr, cs, info, delay_ms=1)  # 实时模式不阻塞订阅
            if key in (27, ord("q")):
                print("[collect] 用户退出")
                break
    finally:
        node.destroy_node()
        rclpy.shutdown()
        if not args.no_window:
            cv2.destroyAllWindows()


def run_images(args, col, images, source_desc, pattern):
    """images: [(name, bgr_uint8), ...]，来自 bag 或文件夹。"""
    print(f"[collect] {source_desc}：载入 {len(images)} 帧候选")
    for _name, bgr in images:
        if col.reached_max():
            break
        now = time.time()
        cs, angle, desc = detect_chessboard(bgr, pattern,
                                            args.min_valid_ratio, args.min_box_ratio)
        info = desc
        if cs is not None and col.can_save(now):
            col.save(bgr, cs, angle, now)
            info = f"Angle:{angle:.1f} deg"
        key = col.show(bgr, cs, info)
        if key in (27, ord("q")):
            print("[collect] 用户退出")
            break
    if not args.no_window:
        cv2.destroyAllWindows()


def main(argv=None):
    args = build_parser().parse_args(argv)
    pattern = (args.cols, args.rows)
    image_topic = args.image_topic or CFG.IMG_TOPIC

    if args.source == "bag":
        if not args.bag:
            raise SystemExit("source=bag 需要 --bag")
        # chessboard_calib.load_from_bag 内部读 CFG.IMG_TOPIC，这里同步用户指定话题
        CFG.IMG_TOPIC = image_topic
        images = CB.load_from_bag(args.bag, max_images=max(args.max_images * 4, 40),
                                  bag_root=args.bag_root)
        source_desc = f"bag:{args.bag} topic:{image_topic}"
        interval = args.min_interval if args.min_interval is not None else 0.0
        col = Collector(args, source_desc, interval)
        run_images(args, col, images, source_desc, pattern)
    elif args.source == "folder":
        if not args.folder:
            raise SystemExit("source=folder 需要 --folder")
        images = CB.load_from_folder(args.folder, max_images=max(args.max_images * 4, 40))
        source_desc = f"folder:{args.folder}"
        interval = args.min_interval if args.min_interval is not None else 0.0
        col = Collector(args, source_desc, interval)
        run_images(args, col, images, source_desc, pattern)
    else:
        interval = args.min_interval if args.min_interval is not None else 1.0
        col = Collector(args, f"topic:{image_topic}", interval)
        try:
            run_topic(args, col, pattern, image_topic)
        except KeyboardInterrupt:
            print("[collect] 收到停止信号，收尾并写入清单…")

    col.write_manifest()
    return 0


if __name__ == "__main__":
    sys.exit(main())
