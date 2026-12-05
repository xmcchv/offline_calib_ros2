# -*- coding: utf-8 -*-
"""基础配置 API：bag 列表、GUI 参数、bag 根目录。"""
import glob
import os

from flask import Blueprint, jsonify, request

import config as CFG
from .state import _apply_config, _dir_size_mb

bp = Blueprint("basic", __name__)


@bp.route("/api/bags")
def api_bags():
    # ROS2：扫描 bag 根目录下含 db3 的 rosbag2 目录
    bags = sorted(os.path.basename(os.path.dirname(p))
                  for p in glob.glob(f"{CFG.BAG_ROOT}/*/*.db3"))
    # 抽取产物有三类：抽查图 / 累计点云 / 帧同步数据；任一存在即视为已抽取。
    extracted = set()
    for pattern in (f"{CFG.DATA_DIR}/*_img_*.png",
                    f"{CFG.DATA_DIR}/*_cloud.npy",
                    f"{CFG.DATA_DIR}/*_frames.npz"):
        for p in glob.glob(pattern):
            fn = os.path.basename(p)
            for suffix in ("_img_", "_cloud.npy", "_frames.npz"):
                if suffix in fn:
                    extracted.add(fn.split(suffix)[0])
                    break
    return jsonify({
        "bags": [{"name": b, "extracted": b in extracted,
                  "size_mb": _dir_size_mb(os.path.join(CFG.BAG_ROOT, b))}
                 for b in bags],
        "selected": CFG.BAGS,
        "scope": CFG.ACTIVE_SCOPE, "bag_root": CFG.BAG_ROOT,
        "data_dir": CFG.DATA_DIR,
    })


@bp.route("/api/aruco_order", methods=["POST"])
def api_aruco_order():
    """从抽取图像自动识别 ArUco ID 在 board_geometry 槽位中的顺序。

    枚举检测到的 4 个 ID 的全部 24 种排列，按 PnP 重投影 RMS 评分，
    多图取均值。K/D 与板子尺寸优先用前端当前值（未传则用 CFG）。
    """
    data = request.get_json(force=True) or {}
    bag = str(data.get("bag") or "").strip()
    if bag:
        paths = sorted(glob.glob(f"{CFG.DATA_DIR}/{bag}_img_*.png"))
    else:
        paths = sorted(glob.glob(f"{CFG.DATA_DIR}/*_img_*.png"))
    if not paths:
        return jsonify({"ok": False, "reason": "没有找到抽取图像，请先抽取数据"})

    K = data.get("K") or CFG.K_BAG
    D = data.get("D") or CFG.D_BAG
    geom = data.get("geometry") or {}

    def gv(key, default):
        try:
            return float(geom.get(key, default))
        except (TypeError, ValueError):
            return float(default)

    import camera_detect as CD
    try:
        r = CD.auto_detect_id_order(
            paths, K=K, D=D,
            marker_size=gv("MARKER_SIZE", CFG.MARKER_SIZE),
            dw_qr=gv("DELTA_WIDTH_QR", CFG.DELTA_WIDTH_QR),
            dh_qr=gv("DELTA_HEIGHT_QR", CFG.DELTA_HEIGHT_QR))
    except Exception as e:
        return jsonify({"ok": False, "reason": f"识别异常: {e}"})
    r["bag"] = bag or "all"
    r["n_images_scanned"] = len(paths)
    return jsonify(r)


@bp.route("/api/config", methods=["GET", "POST"])
def api_config():
    if request.method == "POST":
        data = request.get_json(force=True) or {}
        # 几何参数改完立即生效，并写入 config/settings.json（重启后仍保留）
        if data.get("geometry"):
            CFG.apply_geometry(data["geometry"], persist=True)
        _apply_config(data)
        # K/D 由 GUI 编辑时单独持久化（标定按钮走 /api/config 的 K_BAG/D_BAG）
        if data.get("K_BAG") and data.get("D_BAG"):
            CFG.set_intrinsics(data["K_BAG"], data["D_BAG"])
        if data.get("ROI_DB") is not None:
            CFG.set_roi_db(data["ROI_DB"])
        # 「话题确认」人工确认的图像/点云话题，持久化到 settings.json
        if data.get("IMG_TOPIC") is not None or data.get("PC_TOPIC") is not None:
            CFG.set_topics(data.get("IMG_TOPIC"), data.get("PC_TOPIC"))
        return jsonify({"ok": True, "geometry": CFG.geometry_dict(), "K_SOURCE": CFG.K_SOURCE,
                        "IMG_TOPIC": CFG.IMG_TOPIC, "PC_TOPIC": CFG.PC_TOPIC})
    return jsonify({
        "K_BAG": CFG.K_BAG, "D_BAG": CFG.D_BAG,
        "K_USER": CFG.K_USER, "D_USER": CFG.D_USER,
        "K_SOURCE": CFG.K_SOURCE,
        "IMG_TOPIC": CFG.IMG_TOPIC, "PC_TOPIC": CFG.PC_TOPIC,
        "bag_root": CFG.BAG_ROOT, "bag_root_default": CFG.BAG_ROOT_DEFAULT,
        "geometry": CFG.geometry_dict(),
        "ROI_DB": CFG.ROI_DB,
    })


@bp.route("/api/detectors")
def api_detectors():
    """列出已注册检测器（统一检测契约的可观测入口）。"""
    import detectors as DET
    types = DET.registered_types()
    t = CFG.load_target()
    return jsonify(ok=True, active_type=t.get("type"),
                   feature_type=t.get("feature_type"), types=types)


@bp.route("/api/targets", methods=["GET", "POST"])
def api_targets():
    """靶标库：GET 列出全部靶标与当前活动靶标；POST 切换活动靶标。

    切换会清除 settings.json 的 geometry 实测覆盖（那是旧靶标专属），
    使新靶标的默认几何生效；如需保留实测值可传 reset_geometry=false。
    """
    if request.method == "POST":
        data = request.get_json(force=True) or {}
        tid = data.get("target_id")
        if not tid:
            return jsonify(ok=False, reason="缺少 target_id")
        try:
            t = CFG.set_active_target(tid,
                                      reset_geometry=bool(data.get("reset_geometry", True)))
        except ValueError as e:
            return jsonify(ok=False, reason=str(e))
        return jsonify(ok=True, active=CFG.active_target_id(),
                       geometry=CFG.geometry_dict(), target=t)
    return jsonify(ok=True, active=CFG.active_target_id(),
                   targets=CFG.list_targets(), geometry=CFG.geometry_dict())


@bp.route("/api/bag_topics", methods=["POST"])
def api_bag_topics():
    """只读扫描选中 bag 的话题（不遍历消息、不抽取数据），供人工确认图像/点云话题。

    返回每个 bag 的话题清单（类型/消息数）、当前配置话题是否存在、候选话题，
    以及跨 bag 一致的推荐值。推荐仅作展示，实际使用以用户点「确认话题」为准。
    """
    data = request.get_json(force=True) or {}
    bags = data.get("bags") or []
    root = data.get("bag_root") or CFG.BAG_ROOT
    if not bags:
        return jsonify(ok=False, error="请先选择 bag")
    from bag_extract import list_bag_topics, topic_candidates
    per_bag, all_names, warnings = {}, [], []
    for b in bags:
        try:
            topics = list_bag_topics(b, bag_root=root)
        except Exception as e:
            per_bag[b] = dict(ok=False, reason=str(e), topics=[],
                              image_candidates=[], cloud_candidates=[])
            warnings.append(f"{b}: 读取失败 {e}")
            continue
        names = [t["topic"] for t in topics]
        all_names.append(names)
        ic = topic_candidates(names, "image")
        pc = topic_candidates(names, "cloud")
        per_bag[b] = dict(ok=True, topics=topics, image_candidates=ic, cloud_candidates=pc,
                          img_exists=CFG.IMG_TOPIC in names, pc_exists=CFG.PC_TOPIC in names)

    def suggest(kind, configured):
        if all_names and all(configured in names for names in all_names):
            return configured
        sets = [set(topic_candidates(names, kind)) for names in all_names]
        common = set.intersection(*sets) if sets else set()
        return next(iter(common)) if len(common) == 1 else None

    # 话题索引（按名字聚合，列出出现该话题的 bag）
    index = {}
    for b, info in per_bag.items():
        for t in info.get("topics", []):
            e = index.setdefault(t["topic"], dict(topic=t["topic"], type=t["type"],
                                                  count=t["count"], bags=[]))
            e["bags"].append(b)
    sug_i, sug_p = suggest("image", CFG.IMG_TOPIC), suggest("cloud", CFG.PC_TOPIC)
    if sug_i and sug_i != CFG.IMG_TOPIC:
        warnings.append(f"当前图像话题 {CFG.IMG_TOPIC} 不适用于所选 bag，推荐 {sug_i}（需人工确认）")
    if sug_p and sug_p != CFG.PC_TOPIC:
        warnings.append(f"当前点云话题 {CFG.PC_TOPIC} 不适用于所选 bag，推荐 {sug_p}（需人工确认）")
    return jsonify(ok=True, bag_root=root,
                   configured=dict(img_topic=CFG.IMG_TOPIC, pc_topic=CFG.PC_TOPIC),
                   suggest=dict(img_topic=sug_i, pc_topic=sug_p),
                   topics=sorted(index.values(), key=lambda x: x["topic"]),
                   image_candidates=sorted({t for x in per_bag.values()
                                            for t in x.get("image_candidates", [])}),
                   cloud_candidates=sorted({t for x in per_bag.values()
                                            for t in x.get("cloud_candidates", [])}),
                   per_bag=per_bag, warnings=warnings)


@bp.route("/api/bag_root", methods=["GET", "POST"])
def api_bag_root():
    """读取 / 修改指定作用域的 bag 根目录，自动持久化到 settings.json。

    scope 可由 query 或 body 传入（intrinsic/a/b/c/hand_eye），缺省为当前活动作用域。
    五个作用域各自独立，改一个不会联动其它方法。
    """
    scope = (request.args.get("scope") or
             ((request.get_json(silent=True) or {}).get("scope") if request.is_json else None)
             or CFG.ACTIVE_SCOPE)
    if request.method == "POST":
        data = request.get_json(force=True)
        path = data.get("bag_root", "")
        try:
            root = CFG.set_bag_root(path, scope=scope)
        except Exception as e:
            return jsonify({"ok": False, "error": str(e)}), 400
        return jsonify({"ok": True, "scope": scope, "bag_root": root,
                        "msg": f"{CFG.SCOPE_LABELS[scope]} bag 根目录已设为 {root}"})
    # GET：返回该作用域的配置 + 目录下的 bag 列表
    root = CFG.BAG_ROOTS[scope]
    bags = sorted(os.path.basename(os.path.dirname(p))
                  for p in glob.glob(os.path.join(root, "*", "*.db3")))
    return jsonify({"ok": True, "scope": scope, "bag_root": root,
                    "bag_root_default": CFG.BAG_ROOT_DEFAULT, "bags": bags})


@bp.route("/api/scope_paths")
def api_scope_paths():
    """返回全部作用域的 bag 根目录 / 抽取目录，供前端一次性初始化独立状态。"""
    return jsonify({"ok": True, "scopes": CFG.all_scope_paths(),
                    "active": CFG.ACTIVE_SCOPE})
