# -*- coding: utf-8 -*-
"""流水线第⓪步：数据采集 API。

GUI 不直接依赖 rclpy，而是封装 scripts/ 下两个独立脚本：
  record_bag.py         ->  ros2 bag record（sqlite3，兼容后续抽取/标定）
  collect_calib_img.py  ->  棋盘格采集（topic 用 rclpy+cv_bridge 弹窗预览；
                             bag/folder 用 rosbags/文件读取，纯 Python）

所有采集都在后台子进程执行，日志通过 /api/acquire/status 轮询。
支持本机执行、经 ssh 在 ROS2 主机执行，以及先 source setup.bash。
"""
import glob
import os
import shlex
import signal
import subprocess
import sys
import threading
import time

from flask import Blueprint, jsonify, request

import config as CFG
from .state import ACQ_JOB

bp = Blueprint("acquire", __name__)

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RECORD_SCRIPT = os.path.join(HERE, "scripts", "record_bag.py")
COLLECT_SCRIPT = os.path.join(HERE, "scripts", "collect_calib_img.py")
REMOTE_DEFAULT = "~/offline_calib_ros2/scripts"

_PROC = {"handle": None}
_STOPPED = {"flag": False}
_START_TIME = {"t": 0.0}
_BEFORE_IMAGES = {"n": 0}


def _log(msg):
    ACQ_JOB["log"].append(str(msg).rstrip())
    if len(ACQ_JOB["log"]) > 500:
        ACQ_JOB["log"] = ACQ_JOB["log"][-500:]


def _q(x):
    return shlex.quote(str(x))


def _remote_cmd(script, args, ssh, ros_setup, remote_script=None):
    target = _q(remote_script or os.path.join(REMOTE_DEFAULT, os.path.basename(script)))
    parts = []
    if ros_setup:
        parts.append("source " + _q(ros_setup) + " &&")
    parts += ["python3", target] + [_q(a) for a in args]
    return ["ssh", ssh, " ".join(parts)]


def _local_cmd(script, args, ros_setup):
    if ros_setup:
        # source 只在 POSIX shell 中有意义；Windows 下用户应改用 --ssh 或 WSL
        inner = "source " + _q(ros_setup) + " && python3 " + _q(script)
        inner += "".join(" " + _q(a) for a in args)
        return ["bash", "-lc", inner]
    return [sys.executable, script] + list(args)


def _build_cmd(script, args, ssh=None, ros_setup=None, remote_script=None):
    if ssh:
        return _remote_cmd(script, args, ssh, ros_setup, remote_script)
    return _local_cmd(script, args, ros_setup)


def _start(kind, cmd):
    if ACQ_JOB["running"]:
        return False, "已有采集任务在运行，请先停止"
    if not os.path.exists(cmd[0]) and cmd[0] not in ("bash", "ssh", sys.executable):
        return False, f"找不到脚本: {cmd[0]}"
    _STOPPED["flag"] = False
    _START_TIME["t"] = time.time()
    _BEFORE_IMAGES["n"] = len(glob.glob(os.path.join(CFG.IMG_DIR, "calib_*.png")))
    ACQ_JOB.update(running=True, kind=kind, log=[], result=None, done=False, error=None)
    try:
        kw = dict(stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                  text=True, bufsize=1, encoding="utf-8", errors="replace")
        if os.name == "posix":
            kw["start_new_session"] = True  # 停止时给整个进程组发信号
        proc = subprocess.Popen(cmd, **kw)
    except Exception as e:
        ACQ_JOB.update(running=False, error=str(e))
        return False, str(e)
    _PROC["handle"] = proc
    _log("$ " + (cmd if isinstance(cmd, str) else " ".join(shlex.quote(c) for c in cmd)))
    threading.Thread(target=_watch, args=(proc, kind), daemon=True).start()
    return True, None


def _count_new_images():
    return len(glob.glob(os.path.join(CFG.IMG_DIR, "calib_*.png"))) - _BEFORE_IMAGES["n"]


def _new_bags():
    out = []
    for d in glob.glob(os.path.join(CFG.BAG_ROOT, "*")):
        if not os.path.isdir(d):
            continue
        try:
            mtime = max(os.path.getmtime(p) for p in glob.glob(os.path.join(d, "*")))
        except ValueError:
            continue
        if mtime >= _START_TIME["t"] - 2 and os.path.exists(os.path.join(d, "metadata.yaml")):
            out.append({"name": os.path.basename(d), "mtime": mtime})
    return sorted(out, key=lambda x: x["mtime"], reverse=True)


def _watch(proc, kind):
    try:
        for line in proc.stdout:
            _log(line)
    except Exception as e:
        _log(f"[acquire] 读取输出失败: {e}")
    rc = proc.wait()
    result = {}
    if kind == "chess":
        n = _count_new_images()
        result = {"new_images": max(n, 0),
                  "image_dir": CFG.IMG_DIR,
                  "manifest": os.path.join(CFG.IMG_DIR, "collection_info.json")}
        _log(f"[acquire] 本次新增棋盘格图像 {max(n, 0)} 张")
    elif kind == "record":
        bags = _new_bags()
        result = {"bags": [b["name"] for b in bags], "stopped": _STOPPED["flag"]}
        if bags:
            _log("[acquire] 新 bag: " + ", ".join(b["name"] for b in bags))
    error = None if rc == 0 or _STOPPED["flag"] else f"进程退出码 {rc}"
    if _STOPPED["flag"]:
        _log("[acquire] 用户已停止采集")
    ACQ_JOB.update(running=False, done=True, error=error, result=result)
    _PROC["handle"] = None


def _common(data):
    return (data.get("ssh") or "").strip() or None, (data.get("ros_setup") or "").strip() or None, \
           (data.get("remote_script") or "").strip() or None


@bp.route("/api/acquire/topics", methods=["POST"])
def api_topics():
    """列出 ROS2 话题及类型（只发现，不启动任务）。"""
    data = request.get_json(force=True) or {}
    ssh, setup, remote = _common(data)
    args = ["--list-topics"]
    if setup:
        args += ["--ros-setup", setup]
    if ssh:
        args += ["--ssh", ssh]
    cmd = [sys.executable, RECORD_SCRIPT] + args
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=25,
                           encoding="utf-8", errors="replace")
        raw = (p.stdout or "") + (p.stderr or "")
    except subprocess.TimeoutExpired:
        return jsonify({"ok": False, "error": "话题发现超时（25s），请检查 ROS2 环境/SSH 连接"})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)})
    lines = [x.strip() for x in raw.splitlines() if x.strip()]
    if p.returncode != 0:
        return jsonify({"ok": False, "error": "话题发现失败（退出码 %s）：%s" %
                        (p.returncode, lines[-1] if lines else "无输出"),
                        "raw": raw, "lines": lines})
    return jsonify({"ok": True, "lines": lines, "raw": raw,
                    "hint": "无 ros2 命令时请安装/配置 ROS2，或在上方填写 ROS2 setup 路径与 SSH 主机"})


@bp.route("/api/acquire/record", methods=["POST"])
def api_record():
    """启动 ros2 bag record（后台子进程）。"""
    data = request.get_json(force=True) or {}
    img = (data.get("image_topic") or "").strip()
    cloud = (data.get("cloud_topic") or "").strip()
    if not img or not cloud:
        return jsonify({"ok": False, "error": "图像话题和点云话题都是必填项"}), 400
    ssh, setup, remote = _common(data)
    args = ["--image-topic", img, "--cloud-topic", cloud,
            "--output", (data.get("output") or "").strip()]
    extras = data.get("extra_topics") or []
    if isinstance(extras, str):
        extras = [x for x in extras.replace(",", " ").split() if x]
    for t in extras:
        args += ["--extra-topic", str(t)]
    if data.get("with_camera_info"):
        args += ["--with-camera-info", "--camera-info-topic",
                 (data.get("camera_info_topic") or "/camera_info").strip()]
    if data.get("with_tf"):
        args.append("--with-tf")
    try:
        duration = float(data.get("duration") or 0)
    except (TypeError, ValueError):
        duration = 0
    if duration > 0:
        args += ["--duration", str(duration)]
    # ssh / ros-setup 由 _build_cmd 在外层包装，不再重复传给脚本
    cmd = _build_cmd(RECORD_SCRIPT, args, ssh, setup, remote)
    ok, err = _start("record", cmd)
    return jsonify({"ok": ok, "error": err}) if not ok else jsonify({"ok": True})


@bp.route("/api/acquire/chessboard", methods=["POST"])
def api_chessboard():
    """启动棋盘格采集（topic / bag / folder）。"""
    data = request.get_json(force=True) or {}
    src = data.get("source", "bag")
    ssh, setup, remote = _common(data)
    args = ["--source", src]
    if src == "bag":
        bag = (data.get("bag") or "").strip()
        if not bag:
            return jsonify({"ok": False, "error": "请选择要采集的 bag"}), 400
        args += ["--bag", bag]
        root = (data.get("bag_root") or "").strip()
        if root:
            args += ["--bag-root", root]
    elif src == "folder":
        folder = (data.get("folder") or "").strip()
        if not folder:
            return jsonify({"ok": False, "error": "请填写图片文件夹路径"}), 400
        args += ["--folder", folder]
    else:
        args += ["--image-topic", (data.get("image_topic") or CFG.IMG_TOPIC).strip()]
    try:
        cols, rows = int(data.get("cols", 7)), int(data.get("rows", 4))
        mx = int(data.get("max_images", 30))
        interval = float(data.get("min_interval") or 0)
    except (TypeError, ValueError):
        return jsonify({"ok": False, "error": "棋盘格参数必须是数字"}), 400
    args += ["--cols", str(cols), "--rows", str(rows), "--max-images", str(mx)]
    if interval > 0:
        args += ["--min-interval", str(interval)]
    if data.get("no_window"):
        args.append("--no-window")
    cmd = _build_cmd(COLLECT_SCRIPT, args, ssh, setup, remote)
    ok, err = _start("chess", cmd)
    return jsonify({"ok": ok, "error": err}) if not ok else jsonify({"ok": True})


@bp.route("/api/acquire/stop", methods=["POST"])
def api_stop():
    """停止当前采集任务（尽量先发 SIGINT 让脚本收尾）。"""
    proc = _PROC["handle"]
    if not ACQ_JOB["running"] or proc is None:
        return jsonify({"ok": False, "error": "当前没有运行中的采集任务"})
    _STOPPED["flag"] = True
    if os.name == "posix":
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGINT)
        except Exception:
            proc.send_signal(signal.SIGINT)
    else:
        proc.terminate()
    _log("[acquire] 正在停止…")
    return jsonify({"ok": True})


@bp.route("/api/acquire/status")
def api_status():
    d = {k: ACQ_JOB[k] for k in ("running", "kind", "log", "result", "done", "error")}
    if _PROC["handle"] is not None:
        d["elapsed_s"] = round(time.time() - _START_TIME["t"], 1)
    return jsonify(d)
