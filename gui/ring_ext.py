# -*- coding: utf-8 -*-
"""阶段②第三种方法：高反圆环强度检测（方法 C，实验性）。

只做雷达侧圆环检测预览，外参求解复用流水线（与圆孔同为 4 点 SVD）。
结果不写 calibration.json；本模块不提供完整标定，仅验证检测链路。

配置分两层：靶标 JSON 是只读默认模板，GUI 人工确认后的覆盖值存
settings.json 的 method_c 区块；加载时合并，保存时不污染靶标文件。
"""
import os

import numpy as np
from flask import Blueprint, jsonify, request

import config as CFG
from detectors.ring_detect import detect_ring_centers

bp = Blueprint("ring_ext", __name__)


def _target():
    """方法 C 固定使用高反环靶标（与活动靶标无关）。"""
    return CFG.load_target("high_reflect_ring")


@bp.route("/api/ring_ext/config", methods=["GET", "POST"])
def api_config():
    """GET 返回默认+覆盖合并后的参数；POST 保存人工确认的几何/检测参数。"""
    t = _target()
    if request.method == "POST":
        data = request.get_json(force=True) or {}
        if data.get("reset"):
            section = data.get("reset")
            section = section if section in ("geometry", "detection") else None
            cfg = CFG.reset_method_c_config(section)
        else:
            cfg = CFG.set_method_c_config({
                "geometry": data.get("geometry"),
                "detection": data.get("detection"),
            })
        return jsonify(ok=True, saved=cfg["saved"],
                       geometry_saved=cfg["geometry_saved"],
                       detection_saved=cfg["detection_saved"],
                       geometry=cfg["geometry"], detection=cfg["detection"])
    cfg = CFG.load_method_c_config()
    return jsonify(ok=True, target=t, experimental=bool(t.get("experimental")),
                   saved=cfg["saved"],
                   geometry_saved=cfg["geometry_saved"],
                   detection_saved=cfg["detection_saved"],
                   geometry=cfg["geometry"], detection=cfg["detection"])


@bp.route("/api/ring_ext/detect", methods=["POST"])
def api_detect():
    """圆环检测预览。

    输入：bag（用已抽取点云）或 cloud（base64 ndarray，合成数据用）；
          roi 可选 6 元组；geometry/detection 可选覆盖（改完即测，不持久化）。
    返回：阈值诊断、候选圆、4 个圆心与矩形误差；不做外参求解。
    """
    data = request.get_json(force=True) or {}
    cfg = CFG.load_method_c_config()
    g = dict(cfg["geometry"])
    det_cfg = dict(cfg["detection"])
    # 前端当前表单值临时覆盖（不写盘），实现改完即测
    if isinstance(data.get("geometry"), dict):
        g.update(data["geometry"])
    if isinstance(data.get("detection"), dict):
        det_cfg.update(data["detection"])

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
