# -*- coding: utf-8 -*-
"""交互式 3D 可视化与 ROI 框选页的路由、场景数据 API。"""
import json
import os

import numpy as np
from flask import Blueprint, Response, jsonify, request, send_from_directory

import config as CFG
from .scene_builder import _frames_path, _result3d, build_scene
from .state import DEFAULT_MAX_POINTS, WEB_3D_DIR

bp = Blueprint("scene", __name__)


@bp.route("/view3d")
def view3d_index():
    """交互式 3D 可视化页面（供 GUI 的“交互式3D”tab 内嵌）。"""
    return send_from_directory(WEB_3D_DIR, "index.html")


@bp.route("/roi3d")
def roi3d_index():
    """独立 3D ROI 框选页，供第②步「雷达 ROI 确认」iframe 内嵌。"""
    return send_from_directory(WEB_3D_DIR, "roi.html")


@bp.route("/quality_view")
def quality_view_index():
    """质量诊断 3D 页：展示多 bag 标定板位姿与法向分布（供质量 tab 内嵌）。"""
    return send_from_directory(WEB_3D_DIR, "quality.html")


@bp.route("/vendor/<path:fn>")
def vendor(fn):
    return send_from_directory(os.path.join(WEB_3D_DIR, "vendor"), fn)


@bp.route("/api/scenes")
def api_scenes():
    r = _result3d()
    scenes = []
    for s in r["scenes"]:
        n = os.path.exists(f"{CFG.DATA_DIR}/{s['bag']}_cloud.npy")
        fp2 = _frames_path(s["bag"])
        duration_s = 0.0
        if os.path.exists(fp2):
            with np.load(fp2) as fd:
                if "pc_t" in fd and len(fd["pc_t"]) > 1:
                    duration_s = round(float((fd["pc_t"][-1] - fd["pc_t"][0]) / 1e9), 1)
        scenes.append({
            "bag": s["bag"],
            "ready": bool(n),
            "n_centers": len(s.get("lidar", [])),
            "has_frames": os.path.exists(fp2),
            "sync_duration_s": duration_s,
        })
    return jsonify({"scenes": scenes})


@bp.route("/api/scene")
def api_scene():
    bag = request.args.get("bag", "")
    max_points = int(request.args.get("max_points", str(DEFAULT_MAX_POINTS)))
    du = float(request.args.get("du", "0"))
    dv = float(request.args.get("dv", "0"))
    color_mode = request.args.get("mode", "accum")
    if color_mode not in ("accum", "sync"):
        color_mode = "accum"
    try:
        delay = float(request.args.get("delay", "0") or 0)
    except (TypeError, ValueError):
        delay = 0.0
    try:
        data = build_scene(bag, max_points, du=du, dv=dv, color_mode=color_mode, delay=delay)
        return Response(json.dumps(data, ensure_ascii=False), mimetype="application/json")
    except Exception as e:
        return jsonify({"error": str(e)}), 400
