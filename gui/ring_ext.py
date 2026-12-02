# -*- coding: utf-8 -*-
"""阶段②第三种方法：高反圆环强度检测（方法 C，实验性）。

只做雷达侧圆环检测预览，外参求解复用流水线（与圆孔同为 4 点 SVD）。
结果不写 calibration.json；本模块不提供完整标定，仅验证检测链路。
"""
import os

import numpy as np
from flask import Blueprint, jsonify, request

import config as CFG
from detectors.ring_detect import detect_ring_centers
from .scene_builder import b64

bp = Blueprint("ring_ext", __name__)


@bp.route("/api/ring_ext/config")
def api_config():
    t = CFG.load_target("high_reflect_ring")
    return jsonify(ok=True, target=t,
                   experimental=bool(t.get("experimental")),
                   detection=t.get("detection", {}))


@bp.route("/api/ring_ext/detect", methods=["POST"])
def api_detect():
    """圆环检测预览。

    输入：bag（用已抽取点云）或 cloud（base64 ndarray，合成数据用）；
          roi 可选 6 元组；其余检测参数取靶标定义。
    返回：阈值诊断、候选圆、4 个圆心与矩形误差；不做外参求解。
    """
    data = request.get_json(force=True) or {}
    t = CFG.load_target("high_reflect_ring")
    g = t.get("geometry", {})
    det_cfg = t.get("detection", {})

    cloud = data.get("cloud")
    if cloud is not None:
        try:
            raw = np.frombuffer(__import__("base64").b64decode(cloud), dtype=np.float32)
            ncol = int(data.get("n_cols", 5))
            arr = raw.reshape(-1, ncol).astype(float)
        except Exception as e:
            return jsonify(ok=False, reason=f"cloud 解码失败: {e}")
    else:
        bag = data.get("bag", "")
        path = os.path.join(CFG.DATA_DIR, f"{bag}_cloud.npy")
        if not os.path.exists(path):
            return jsonify(ok=False, reason=f"未抽取点云: {path}")
        arr = np.load(path)

    roi = data.get("roi")
    res = detect_ring_centers(arr, roi=roi,
                              dw=g.get("DELTA_WIDTH_CIRC"), dh=g.get("DELTA_HEIGHT_CIRC"),
                              radius=g.get("CIRCLE_RADIUS"), det_cfg=det_cfg)
    out = dict(ok=bool(res["ok"]), reason=res.get("reason", ""),
               threshold_info=res.get("threshold_info"),
               rect_err=res.get("rect_err"),
               candidates=res.get("candidates"),
               experimental=True)
    if res["ok"]:
        out["centers"] = np.asarray(res["centers"], float).round(6).tolist()
    return jsonify(out)
