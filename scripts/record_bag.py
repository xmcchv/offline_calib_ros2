#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ROS2 bag 录制器（CLI 封装，不直接 import rclpy）。

相机/雷达数据采集：必填图像话题 + 点云话题，可追加任意话题，可选录制
camera_info 与 tf/tf_static。真正的订阅、QoS 匹配、CDR 序列化、metadata
写入都由 ROS2 官方命令 ``ros2 bag record`` 完成；本脚本只负责拼命令、
启停进程、显示日志，并强制使用 sqlite3 存储以兼容现有离线流水线。

用法示例（在已 source ROS2 环境的终端里）：
  # 先看有哪些话题
  python scripts/record_bag.py --list-topics

  # 必填两项 + 可选 camera_info / tf + 自定义附加话题
  python scripts/record_bag.py \
      --image-topic /business_vis_image_raw \
      --cloud-topic /points2 \
      --with-camera-info --with-tf \
      --extra-topic /vlm_obstacle_detections \
      --output calib_20261125

  # 只打印命令，不实际录制（无 ROS2 环境也可检查）
  python scripts/record_bag.py --image-topic /img --cloud-topic /pts --dry-run

  # 从 Windows 控制远端 Linux/ROS2 主机
  python scripts/record_bag.py --image-topic /img --cloud-topic /pts \
      --ssh user@robot --ros-setup /opt/ros/humble/setup.bash \
      --output /home/user/data/calib_20261125
"""
import argparse
import os
import shlex
import signal
import subprocess
import sys
import threading
import time

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import config as CFG

DEFAULT_CAMERA_INFO = "/camera_info"
DEFAULT_TF_TOPICS = ["/tf", "/tf_static"]


def build_parser():
    p = argparse.ArgumentParser(
        description="用 ros2 bag record 录制相机/雷达等话题（sqlite3，兼容离线标定）")
    p.add_argument("--image-topic", help="必填：相机图像话题，如 /business_vis_image_raw")
    p.add_argument("--cloud-topic", help="必填：雷达点云话题，如 /points2")
    p.add_argument("--extra-topic", action="append", default=[],
                   help="追加录制任意话题，可重复多次")
    p.add_argument("--with-camera-info", action="store_true",
                   help="同时录制 camera_info 话题")
    p.add_argument("--camera-info-topic", default=DEFAULT_CAMERA_INFO,
                   help=f"camera_info 话题名（默认 {DEFAULT_CAMERA_INFO}）")
    p.add_argument("--with-tf", action="store_true",
                   help="同时录制 /tf 与 /tf_static")
    p.add_argument("--tf-topics", nargs="*", default=DEFAULT_TF_TOPICS,
                   help="覆盖要录制的 tf 话题列表")

    p.add_argument("--output", "-o", default=None,
                   help="输出 bag 目录名或绝对路径（默认 data/rosbag2/rosbag2_<时间戳>）")
    p.add_argument("--bag-root", default=None,
                   help=f"bag 根目录（默认 {CFG.BAG_ROOT}）")
    p.add_argument("--storage", default="sqlite3",
                   help="rosbag2 存储插件（默认 sqlite3，保证 .db3 兼容）")
    p.add_argument("--duration", type=float, default=None,
                   help="录制秒数，到时自动发中断信号；不传则手动 Ctrl+C 停止")

    p.add_argument("--list-topics", action="store_true",
                   help="只执行 ros2 topic list -t 并退出")
    p.add_argument("--dry-run", action="store_true",
                   help="只打印将要执行的命令，不实际录制")
    p.add_argument("--ros-setup", default=None,
                   help="ROS2 setup.bash 路径；给出时用 bash -lc 先 source 再执行")
    p.add_argument("--ssh", default=None,
                   help="远端 ROS2 主机（如 user@robot）；此时 --output 按远端路径解释")
    return p


def _shell_join(parts):
    return " ".join(shlex.quote(str(x)) for x in parts)


def _run_command(cmd, duration=None, ssh=False):
    """执行命令并把输出实时打到stdout；duration 到点发 SIGINT。"""
    print("[record_bag] 执行: " + (cmd if isinstance(cmd, str) else _shell_join(cmd)))
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        shell=isinstance(cmd, str),
    )

    stopper = None
    if duration and duration > 0 and not ssh:
        def _timer():
            time.sleep(duration)
            print(f"\n[record_bag] 达到 {duration}s，发送停止信号…")
            try:
                proc.send_signal(signal.SIGINT)
            except Exception:
                proc.terminate()
        stopper = threading.Thread(target=_timer, daemon=True)
        stopper.start()

    try:
        for line in proc.stdout:
            print(line.rstrip(), flush=True)
    except KeyboardInterrupt:
        print("\n[record_bag] 收到 Ctrl+C，停止录制…")
        try:
            proc.send_signal(signal.SIGINT)
        except Exception:
            proc.terminate()
    finally:
        try:
            rc = proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            rc = proc.wait()
    return rc


def _discover(args):
    cmd = ["ros2", "topic", "list", "-t"]
    if args.ros_setup:
        cmd = ["bash", "-lc", f"source {shlex.quote(args.ros_setup)} && {_shell_join(cmd)}"]
    if args.ssh:
        remote = _shell_join(["ros2", "topic", "list", "-t"])
        if args.ros_setup:
            remote = f"source {shlex.quote(args.ros_setup)} && {remote}"
        cmd = ["ssh", args.ssh, remote]
    return _run_command(cmd, ssh=bool(args.ssh))


def _resolve_output(args):
    out = args.output
    if not out:
        out = "rosbag2_" + time.strftime("%Y_%m_%d-%H_%M_%S")
    if not os.path.isabs(out):
        root = args.bag_root or CFG.BAG_ROOT
        out = os.path.join(root, out)
    out = os.path.normpath(out)
    # ros2 bag record 不允许目录已存在，自动加时间戳避免覆盖
    if os.path.exists(out):
        out = f"{out}_{time.strftime('%H%M%S')}"
    return out


def _summary(out):
    meta = os.path.join(out, "metadata.yaml")
    if not os.path.exists(meta):
        print(f"[record_bag] 未找到 metadata.yaml: {meta}")
        return
    try:
        import yaml
        with open(meta, encoding="utf-8") as f:
            d = yaml.safe_load(f)["rosbag2_bagfile_information"]
        dur = d.get("duration", {}).get("nanoseconds", 0) / 1e9
        print(f"[record_bag] 完成: {out}")
        print(f"[record_bag] 消息数 {d.get('message_count')} · 时长 {dur:.1f}s")
        for item in d.get("topics_with_message_count", []):
            tm = item["topic_metadata"]
            print(f"  {tm['name']}  {tm['type']}  {item['message_count']} 条")
    except Exception as e:
        print(f"[record_bag] 读取 metadata 失败: {e}")


def main(argv=None):
    args = build_parser().parse_args(argv)

    if args.list_topics:
        return _discover(args)

    if not args.image_topic or not args.cloud_topic:
        raise SystemExit("--image-topic 和 --cloud-topic 都是必填项")

    # 组合话题并按首次出现顺序去重
    topics = [args.image_topic, args.cloud_topic]
    topics += list(args.extra_topic)
    if args.with_camera_info:
        topics.append(args.camera_info_topic)
    if args.with_tf:
        topics += list(args.tf_topics)
    seen = set()
    topics = [t for t in topics if not (t in seen or seen.add(t))]

    out = _resolve_output(args)
    # 注意：目录交给 ros2 bag record 自己创建；预先创建反而会报“目录已存在”
    cmd = ["ros2", "bag", "record", "-s", args.storage, "-o", out] + topics

    if args.ros_setup:
        cmd = ["bash", "-lc", f"source {shlex.quote(args.ros_setup)} && {_shell_join(cmd)}"]
    if args.ssh:
        remote = _shell_join(["ros2", "bag", "record", "-s", args.storage, "-o", out] + topics)
        if args.ros_setup:
            remote = f"source {shlex.quote(args.ros_setup)} && {remote}"
        cmd = ["ssh", args.ssh, remote]

    if args.dry_run:
        print("[record_bag] DRY RUN: " +
              (cmd if isinstance(cmd, str) else _shell_join(cmd)))
        print(f"[record_bag] 话题数: {len(topics)} · 输出: {out}")
        return 0

    print(f"[record_bag] 图像话题: {args.image_topic}")
    print(f"[record_bag] 点云话题: {args.cloud_topic}")
    print(f"[record_bag] 附加话题: {topics[2:]}")

    rc = _run_command(cmd, duration=args.duration, ssh=bool(args.ssh))
    if rc == 0 and not args.ssh:
        _summary(out)
    else:
        print(f"[record_bag] 进程退出码: {rc}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
