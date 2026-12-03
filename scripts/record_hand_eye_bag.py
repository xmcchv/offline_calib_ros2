#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""手眼标定 bag 录制器：相机图像 + 机器人末端位姿（+ camera_info）。

与 record_bag.py 同模式：只拼 ros2 bag record 命令，真正的订阅/序列化由
ROS2 完成，强制 sqlite3 以兼容离线抽取。话题名默认从 config/hand_eye.json
读取；当前配置里是 /PLACEHOLDER/... 占位符，实际使用前必须替换。

用法：
  python scripts/record_hand_eye_bag.py --list-topics
  python scripts/record_hand_eye_bag.py --image-topic /cam/image \
      --pose-topic /tf --camera-info-topic /cam/camera_info \
      --with-camera-info --output handeye_01
  python scripts/record_hand_eye_bag.py --image-topic /cam/image \
      --pose-topic /tf --dry-run
"""
import argparse
import os
import shlex
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _p in (_HERE, _ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import config as CFG
from record_bag import _run_command, _resolve_output, _summary, _shell_join


def build_parser():
    p = argparse.ArgumentParser(description="录制手眼标定 bag（图像 + 末端位姿）")
    p.add_argument("--image-topic", help="相机图像话题（覆盖配置）")
    p.add_argument("--pose-topic", help="机器人末端位姿话题，如 /tf（覆盖配置）")
    p.add_argument("--camera-info-topic", help="camera_info 话题（覆盖配置）")
    p.add_argument("--with-camera-info", action="store_true",
                   help="同时录制 camera_info（相机侧 solvePnP 需要内参）")
    p.add_argument("--extra-topic", action="append", default=[],
                   help="追加录制任意话题，可重复")
    p.add_argument("--output", "-o", default=None)
    p.add_argument("--bag-root", default=None)
    p.add_argument("--storage", default="sqlite3")
    p.add_argument("--duration", type=float, default=None)
    p.add_argument("--list-topics", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--ros-setup", default=None)
    p.add_argument("--ssh", default=None)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    cfg = CFG.load_hand_eye_config()
    img = args.image_topic or cfg.get("image_topic")
    pose = args.pose_topic or cfg.get("pose_topic")
    ci = args.camera_info_topic or cfg.get("camera_info_topic")
    if args.list_topics:
        cmd = ["ros2", "topic", "list", "-t"]
        if args.ros_setup:
            cmd = ["bash", "-lc",
                   f"source {shlex.quote(args.ros_setup)} && {_shell_join(cmd)}"]
        if args.ssh:
            remote = _shell_join(["ros2", "topic", "list", "-t"])
            if args.ros_setup:
                remote = f"source {shlex.quote(args.ros_setup)} && {remote}"
            cmd = ["ssh", args.ssh, remote]
        return _run_command(cmd, ssh=bool(args.ssh))

    if not img or not pose:
        raise SystemExit("--image-topic 与 --pose-topic 必填（或在 hand_eye.json 中配置）")
    if "/PLACEHOLDER/" in img or "/PLACEHOLDER/" in pose:
        raise SystemExit("话题仍是占位符（/PLACEHOLDER/...），请先填真实话题；"
                         "可先运行 --list-topics 查看 ROS2 话题列表")

    topics = [img, pose]
    if args.with_camera_info and ci:
        topics.append(ci)
    topics += list(args.extra_topic)
    seen = set()
    topics = [t for t in topics if not (t in seen or seen.add(t))]

    class _Out:
        pass
    oa = _Out()
    oa.output, oa.bag_root = args.output, args.bag_root
    out = _resolve_output(oa)
    record = ["ros2", "bag", "record", "-s", args.storage, "-o", out] + topics
    if args.ros_setup:
        record = ["bash", "-lc",
                  f"source {shlex.quote(args.ros_setup)} && {_shell_join(record)}"]
    if args.ssh:
        remote = _shell_join(
            ["ros2", "bag", "record", "-s", args.storage, "-o", out] + topics)
        if args.ros_setup:
            remote = f"source {shlex.quote(args.ros_setup)} && {remote}"
        record = ["ssh", args.ssh, remote]
    if args.dry_run:
        print("[record_hand_eye] DRY RUN: " +
              (record if isinstance(record, str) else _shell_join(record)))
        print(f"[record_hand_eye] 话题数 {len(topics)} · 输出 {out}")
        return 0

    print(f"[record_hand_eye] 图像: {img} · 位姿: {pose} · camera_info: "
          f"{ci if args.with_camera_info else '不录制'}")
    rc = _run_command(record, duration=args.duration, ssh=bool(args.ssh))
    if rc == 0 and not args.ssh:
        _summary(out)
    return rc


if __name__ == "__main__":
    sys.exit(main())
