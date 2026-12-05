# -*- coding: utf-8 -*-
"""手眼标定 GUI API：真实 bag 驱动的完整流水线 + 合成演示。

三阶段与相机-雷达流水线一一对应：
  ⓪ 话题配置/录制 → ① bag 抽取·检测·AX=XB 求解 → ② 结果检验
话题名来自 config/hand_eye.json（占位符不会被静默兜底）。
录制在后台子进程执行，抽取/检测/求解同步执行并通过 JSON 返回日志。
"""
import os
import shlex
import signal
import subprocess
import sys
import threading
import time

import numpy as np
from flask import Blueprint, jsonify, request

import config as CFG
from hand_eye import (FORM_SEMANTICS, solve_hand_eye, synthesize, verify)
from hand_eye_extract import (is_placeholder, list_bag_topics, list_bags,
                              process_bag, topic_candidates)
from hand_eye_pipeline import load_result, solve_from_bag

bp = Blueprint("hand_eye_ext", __name__)

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RECORD_SCRIPT = os.path.join(_HERE, "scripts", "record_hand_eye_bag.py")
_CONFIG_KEYS = ("image_topic", "pose_topic", "pose_type", "base_frame",
                "tool_frame", "camera_info_topic", "target_type", "pattern",
                "square_m", "marker_size", "pair_tol_ns", "min_motion")

_JOB = dict(running=False, kind=None, log=[], result=None, done=False,
            error=None, started=0.0)
_PROC = {"handle": None}
_STOPPED = {"flag": False}


def _log(msg):
    _JOB["log"].append(str(msg).rstrip())
    if len(_JOB["log"]) > 500:
        _JOB["log"] = _JOB["log"][-500:]


def _build_cmd(script, args, data):
    ssh = (data.get("ssh") or "").strip() or None
    setup = (data.get("ros_setup") or "").strip() or None
    remote = (data.get("remote_script") or "").strip() or None
    if ssh:
        target = shlex.quote(remote or os.path.join("~", "offline_calib_ros2",
                                                   "scripts", os.path.basename(script)))
        parts = []
        if setup:
            parts.append("source " + shlex.quote(setup) + " &&")
        parts += ["python3", target] + [shlex.quote(str(a)) for a in args]
        return ["ssh", ssh, " ".join(parts)]
    if setup:
        inner = "source " + shlex.quote(setup) + " && python3 " + shlex.quote(script)
        inner += "".join(" " + shlex.quote(str(a)) for a in args)
        return ["bash", "-lc", inner]
    return [sys.executable, script] + list(args)


def _start(kind, cmd):
    if _JOB["running"]:
        return False, "已有手眼采集任务在运行，请先停止"
    _STOPPED["flag"] = False
    _JOB.update(running=True, kind=kind, log=[], result=None, done=False,
                error=None, started=time.time())
    try:
        kw = dict(stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                  text=True, bufsize=1, encoding="utf-8", errors="replace")
        if os.name == "posix":
            kw["start_new_session"] = True
        proc = subprocess.Popen(cmd, **kw)
    except Exception as e:
        _JOB.update(running=False, error=str(e))
        return False, str(e)
    _PROC["handle"] = proc
    _log("$ " + " ".join(shlex.quote(str(c)) for c in cmd))
    threading.Thread(target=_watch, args=(proc, kind), daemon=True).start()
    return True, None


def _watch(proc, kind):
    try:
        for line in proc.stdout:
            _log(line)
    except Exception as e:
        _log(f"[hand_eye] 读取输出失败: {e}")
    rc = proc.wait()
    _JOB.update(running=False, done=True,
                error=None if (rc == 0 or _STOPPED["flag"]) else f"进程退出码 {rc}",
                result={"kind": kind, "stopped": _STOPPED["flag"]})
    _PROC["handle"] = None


# ---------------- 配置 / 话题 / bag ----------------

@bp.route("/api/hand_eye/config")
def api_config():
    cfg = CFG.load_hand_eye_config()
    placeholders = [k for k in ("image_topic", "pose_topic", "camera_info_topic")
                    if is_placeholder(cfg.get(k))]
    return jsonify(ok=True, config=cfg, placeholders=placeholders,
                   experimental=True,
                   note="话题名均为占位符，请按真实 bag 修改后保存")


@bp.route("/api/hand_eye/config", methods=["POST"])
def api_config_save():
    data = request.get_json(force=True) or {}
    if data.get("reset"):
        try:
            os.remove(CFG.HAND_EYE_CONFIG_JSON)
        except FileNotFoundError:
            pass
        return jsonify(ok=True, config=CFG.load_hand_eye_config(), reset=True)
    cur = CFG.load_hand_eye_config()
    for k in _CONFIG_KEYS:
        if k in data:
            cur[k] = data[k]
    cfg = CFG.save_hand_eye_config(cur)
    placeholders = [k for k in ("image_topic", "pose_topic", "camera_info_topic")
                    if is_placeholder(cfg.get(k))]
    return jsonify(ok=True, config=cfg, placeholders=placeholders)


@bp.route("/api/hand_eye/topics", methods=["POST"])
def api_topics():
    """发现 ROS2 话题（只发现，不录制）。"""
    data = request.get_json(force=True) or {}
    cmd = _build_cmd(RECORD_SCRIPT, ["--list-topics"], data)
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=25,
                           encoding="utf-8", errors="replace")
        raw = (p.stdout or "") + (p.stderr or "")
    except subprocess.TimeoutExpired:
        return jsonify(ok=False, error="话题发现超时（25s），请检查 ROS2 环境 / SSH")
    except Exception as e:
        return jsonify(ok=False, error=str(e))
    lines = [x.strip() for x in raw.splitlines() if x.strip()]
    if p.returncode != 0:
        return jsonify(ok=False, error="话题发现失败：" + (lines[-1] if lines else "无输出"),
                       lines=lines, raw=raw)
    return jsonify(ok=True, lines=lines, raw=raw,
                   image_candidates=[x.split()[0] for x in lines
                                     if topic_candidates([x.split()[0]], "image")],
                   pose_candidates=[x.split()[0] for x in lines
                                    if topic_candidates([x.split()[0]], "pose")])


@bp.route("/api/hand_eye/bags")
def api_bags():
    # 手眼只用自己作用域的 bag 根目录，与相机-雷达五个作用域互不串扰
    root = CFG.BAG_ROOTS["hand_eye"]
    names = list_bags(bag_root=root)
    extracted = [n for n in names
                 if os.path.isfile(os.path.join(CFG.HAND_EYE_DATA_DIR,
                                                f"{n}_hand_eye.npz"))]
    return jsonify(ok=True, bags=names, extracted=extracted,
                   bag_root=root, scope="hand_eye")


@bp.route("/api/hand_eye/bag_topics", methods=["POST"])
def api_bag_topics():
    """列出单个 bag 的话题并给出候选/占位提示（人工确认用）。"""
    data = request.get_json(force=True) or {}
    name = (data.get("bag") or "").strip()
    if not name:
        return jsonify(ok=False, error="请选择 bag")
    try:
        topics = list_bag_topics(name, data.get("bag_root") or CFG.BAG_ROOTS["hand_eye"])
    except Exception as e:
        return jsonify(ok=False, error=f"读取 bag 话题失败: {e}")
    names = [t["topic"] for t in topics]
    cfg = CFG.load_hand_eye_config()
    return jsonify(ok=True, topics=topics,
                   configured=dict(image_topic=cfg.get("image_topic"),
                                   pose_topic=cfg.get("pose_topic")),
                   image_candidates=topic_candidates(names, "image"),
                   pose_candidates=topic_candidates(names, "pose"),
                   placeholders=[k for k in ("image_topic", "pose_topic")
                                 if is_placeholder(cfg.get(k))])


# ---------------- 录制 ----------------

@bp.route("/api/hand_eye/record", methods=["POST"])
def api_record():
    data = request.get_json(force=True) or {}
    cfg = CFG.load_hand_eye_config()
    img = (data.get("image_topic") or cfg.get("image_topic") or "").strip()
    pose = (data.get("pose_topic") or cfg.get("pose_topic") or "").strip()
    if is_placeholder(img) or is_placeholder(pose):
        return jsonify(ok=False, error="图像/位姿话题仍是占位符，请先在配置中填写真实话题")
    args = ["--image-topic", img, "--pose-topic", pose]
    if data.get("with_camera_info"):
        args += ["--with-camera-info", "--camera-info-topic",
                 (data.get("camera_info_topic") or cfg.get("camera_info_topic") or "").strip()]
    if (data.get("output") or "").strip():
        args += ["--output", data["output"].strip()]
    try:
        duration = float(data.get("duration") or 0)
    except (TypeError, ValueError):
        duration = 0
    if duration > 0:
        args += ["--duration", str(duration)]
    ok, err = _start("record", _build_cmd(RECORD_SCRIPT, args, data))
    return jsonify(ok=ok, error=err) if not ok else jsonify(ok=True)


@bp.route("/api/hand_eye/record/status")
def api_record_status():
    d = {k: _JOB[k] for k in ("running", "kind", "log", "result", "done", "error")}
    if _JOB["running"]:
        d["elapsed_s"] = round(time.time() - _JOB["started"], 1)
    return jsonify(d)


@bp.route("/api/hand_eye/record/stop", methods=["POST"])
def api_record_stop():
    proc = _PROC["handle"]
    if not _JOB["running"] or proc is None:
        return jsonify(ok=False, error="当前没有运行中的手眼采集任务")
    _STOPPED["flag"] = True
    if os.name == "posix":
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGINT)
        except Exception:
            proc.send_signal(signal.SIGINT)
    else:
        proc.terminate()
    _log("[hand_eye] 正在停止…")
    return jsonify(ok=True)


# ---------------- 抽取 / 求解 / 结果 ----------------

@bp.route("/api/hand_eye/extract", methods=["POST"])
def api_extract():
    data = request.get_json(force=True) or {}
    name = (data.get("bag") or "").strip()
    if not name:
        return jsonify(ok=False, error="请选择要抽取的 bag")
    cfg = CFG.load_hand_eye_config()
    for k in ("image_topic", "pose_topic"):
        if (data.get(k) or "").strip():
            cfg[k] = data[k].strip()
    if data.get("pose_type"):
        cfg["pose_type"] = data["pose_type"]
    for k in ("base_frame", "tool_frame"):
        if (data.get(k) or "").strip():
            cfg[k] = data[k].strip()
    logs = []

    def cb(msg):
        logs.append(str(msg))

    # 手眼抽取固定用 hand_eye 作用域根目录，避免误用相机-雷达的路径
    res = process_bag(name, bag_root=CFG.BAG_ROOTS["hand_eye"], cfg=cfg, log_cb=cb)
    res["log"] = logs
    return jsonify(res), (200 if res.get("ok") else 400)


@bp.route("/api/hand_eye/solve_bag", methods=["POST"])
def api_solve_bag():
    data = request.get_json(force=True) or {}
    name = (data.get("bag") or "").strip()
    if not name:
        return jsonify(ok=False, error="请选择 bag")
    form = data.get("form", "eye_in_hand")
    if form not in FORM_SEMANTICS:
        return jsonify(ok=False, error="form 必须是 eye_in_hand 或 eye_to_hand")
    cfg = CFG.load_hand_eye_config()
    for k in ("target_type", "square_m", "marker_size"):
        if k in data and data[k] not in (None, ""):
            cfg[k] = data[k]
    try:
        cfg["pattern"] = [int(x) for x in (data.get("pattern") or cfg.get("pattern", [7, 4]))]
    except (TypeError, ValueError):
        return jsonify(ok=False, error="pattern 必须是两个整数")
    logs = []

    def cb(msg):
        logs.append(str(msg))

    res = solve_from_bag(name, form, cfg, cb, refine=data.get("refine", True))
    res["log"] = logs
    return jsonify(res), (200 if res.get("ok") else 400)


@bp.route("/api/hand_eye/result")
def api_result():
    return jsonify(load_result())


# ---------------- 合成演示 / 手动位姿（保留，便于无数据验证） ----------------

@bp.route("/api/hand_eye/forms")
def api_forms():
    return jsonify(ok=True, forms=FORM_SEMANTICS,
                   note="实验性：真实 bag 流水线 + 合成演示；合成结果不写 hand_eye_result.json")


@bp.route("/api/hand_eye/demo", methods=["POST"])
def api_demo():
    data = request.get_json(force=True) or {}
    form = data.get("form", "eye_in_hand")
    if form not in FORM_SEMANTICS:
        return jsonify(ok=False, reason="form 必须是 eye_in_hand 或 eye_to_hand")
    try:
        n = int(data.get("n_poses", 12))
        noise = float(data.get("noise", 0.0005))
        seed = int(data.get("seed", 0))
        if not 2 <= n <= 60:
            return jsonify(ok=False, reason="n_poses 需在 2~60 之间")
        if not 0 <= noise <= 0.02:
            return jsonify(ok=False, reason="noise 需在 0~0.02 之间")
    except (TypeError, ValueError) as e:
        return jsonify(ok=False, reason=f"参数需为数字: {e}")
    demo = synthesize(form, n_poses=n, noise=noise, seed=seed)
    res = verify(solve_hand_eye(demo["robot_poses"], demo["camera_poses"], form),
                 demo["true_X"])
    res.update(ok=True, experimental=True, demo=True, n_poses=n, noise=noise, seed=seed,
               true_X=np.asarray(demo["true_X"]).round(6).tolist(),
               robot_poses=np.asarray(demo["robot_poses"]).round(6).tolist(),
               camera_poses=np.asarray(demo["camera_poses"]).round(6).tolist())
    return jsonify(res)


@bp.route("/api/hand_eye/solve", methods=["POST"])
def api_solve():
    data = request.get_json(force=True) or {}
    form = data.get("form", "eye_in_hand")
    if form not in FORM_SEMANTICS:
        return jsonify(ok=False, reason="form 必须是 eye_in_hand 或 eye_to_hand")
    robot, camera = data.get("robot_poses"), data.get("camera_poses")
    if not isinstance(robot, list) or not isinstance(camera, list):
        return jsonify(ok=False, reason="robot_poses / camera_poses 需为 4×4 矩阵列表")
    try:
        res = solve_hand_eye(robot, camera, form, refine=data.get("refine", True))
    except ValueError as e:
        return jsonify(ok=False, reason=str(e))
    res["experimental"] = True
    return jsonify(res)
