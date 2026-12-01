# -*- coding: utf-8 -*-
"""流水线第③步：静态可视化图片输出。

为每个场景生成一张 2x2 复合图：
  左上  lidar board-plane view：雷达点投到标定板平面，绿框/绿圈 + 各孔误差
  右上  lidar cloud (oblique view)：板面附近的点云从相机视角斜视投影
  左下  RGB 彩色点云映射：全部点云投影取色，带逐像素 z-buffer 与低强度点过滤
  右下  joint T + reproj：图像上的圆心重投影叠加

纯 OpenCV + numpy 生成，输出到 output/viz_report/，由 GUI 阶段③的子 tab 展示。
"""
import glob
import json
import os
import threading

import cv2
import numpy as np
from flask import Blueprint, jsonify, request, send_from_directory

import config as CFG
from validate import evaluate, image_for, load_result, project
from .scene_builder import (_board_outline_segments, _ring_segments,
                            board_point_mask, intensity_colors)
from .state import INTENSITY_MIN_DEFAULT, USE_INTENSITY_FILTER, VIZ_JOB

bp = Blueprint("viz_report", __name__)

OUT_DIR = os.path.join(CFG.OUT_DIR, "viz_report")
# 静态图不是 WebGL，采样 80 万点足够覆盖图像像素，同时避免 460 万点全量投影卡顿
MAX_SAMPLE = 800000
PANEL_W, PANEL_H = CFG.IMAGE_WIDTH, CFG.IMAGE_HEIGHT

_LABELS = ["R1", "R2", "R3", "R4"]


def _log(msg):
    VIZ_JOB["log"].append(str(msg))
    if len(VIZ_JOB["log"]) > 300:
        VIZ_JOB["log"] = VIZ_JOB["log"][-300:]


def _sample(a):
    if len(a) <= MAX_SAMPLE:
        return a
    return a[np.linspace(0, len(a) - 1, MAX_SAMPLE).astype(int)]


def _board_frame(centers):
    """由 4 个雷达圆心得到板面中心、宽轴/高轴/法向（长边为板宽）。"""
    c4 = np.asarray(centers, float)
    c = c4.mean(0)
    d = [np.linalg.norm(c4[i] - c4[0]) for i in (1, 2, 3)]
    near = sorted(range(1, 4), key=lambda i: d[i - 1])[:2]
    ea, eb = c4[near[0]] - c4[0], c4[near[1]] - c4[0]
    ew, eh = (ea, eb) if np.linalg.norm(ea) >= np.linalg.norm(eb) else (eb, ea)
    u = ew / np.linalg.norm(ew)
    n = np.cross(ew, eh)
    n /= np.linalg.norm(n)
    v = np.cross(n, u)
    return c, u, v, n


def _intensity_bgr(inten):
    return (intensity_colors(inten)[:, ::-1] * 255).astype(np.uint8)


def _plot_points(canvas, px, py, colors, radius=1):
    """向量化画小圆点；越界点丢弃。"""
    h, w = canvas.shape[:2]
    ok = np.isfinite(px) & np.isfinite(py) & (px >= 0) & (px < w) & (py >= 0) & (py < h)
    xs, ys = np.clip(px[ok].astype(int), 0, w - 1), np.clip(py[ok].astype(int), 0, h - 1)
    cs = colors[ok]
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dx * dx + dy * dy > radius * radius:
                continue
            yy = np.clip(ys + dy, 0, h - 1)
            xx = np.clip(xs + dx, 0, w - 1)
            canvas[yy, xx] = cs


def _header(canvas, title, sub=""):
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 44), (18, 22, 28), -1)
    cv2.putText(canvas, title, (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
    if sub:
        cv2.putText(canvas, sub, (10, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (170, 190, 215), 1, cv2.LINE_AA)


def _footer(canvas, text):
    h, w = canvas.shape[:2]
    cv2.rectangle(canvas, (0, h - 24), (w, h), (18, 22, 28), -1)
    cv2.putText(canvas, text, (8, h - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (180, 195, 215), 1, cv2.LINE_AA)


def _board_outline_2d(centers, c, u, v, half_w, half_h):
    return np.array([
        c - half_w * u - half_h * v, c + half_w * u - half_h * v,
        c + half_w * u + half_h * v, c - half_w * u + half_h * v,
    ])


def _panel_plane(a, centers, item, T):
    """雷达点投影到板面局部 (u,v) 坐标。"""
    W, H = PANEL_W, PANEL_H
    canvas = np.full((H, W, 3), 15, np.uint8)
    c, u, v, n = _board_frame(centers)
    m = board_point_mask(a[:, :3], centers, plane_th=0.06, margin=0.4)
    p = a[m]
    pu, pv = (p[:, :3] - c) @ u, (p[:, :3] - c) @ v
    half_w, half_h = CFG.BOARD_HALF_W, CFG.BOARD_HALF_H
    margin = 0.12
    scale = min((W - 60) / (2 * (half_w + margin)), (H - 85) / (2 * (half_h + margin)))
    px, py = W / 2 + pu * scale, H / 2 - pv * scale
    _plot_points(canvas, px, py, _intensity_bgr(p[:, 3]), radius=1)

    corners = _board_outline_2d(centers, c, u, v, half_w, half_h)
    cp = np.column_stack([W / 2 + (corners - c) @ u * scale,
                          H / 2 - (corners - c) @ v * scale]).astype(int)
    cv2.polylines(canvas, [cp], True, (0, 255, 0), 2, cv2.LINE_AA)

    ring = _ring_segments(centers)
    rp = np.column_stack([W / 2 + (ring - c) @ u * scale,
                          H / 2 - (ring - c) @ v * scale]).astype(int)
    for i in range(0, len(rp), 2):
        cv2.line(canvas, tuple(rp[i]), tuple(rp[i + 1]), (0, 160, 0), 1, cv2.LINE_AA)

    # 相机侧圆心反变换到雷达系，画洋红十字；绿圈为雷达圆心
    Tlc = np.linalg.inv(np.asarray(T, float))
    cam_l = (Tlc @ np.hstack([np.asarray(item["camera"], float), np.ones((4, 1))]).T).T[:, :3]
    for i in range(4):
        lx, ly = W / 2 + (centers[i] - c) @ u * scale, H / 2 - (centers[i] - c) @ v * scale
        cx, cy = W / 2 + (cam_l[i] - c) @ u * scale, H / 2 - (cam_l[i] - c) @ v * scale
        cv2.circle(canvas, (int(lx), int(ly)), 12, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.drawMarker(canvas, (int(cx), int(cy)), (255, 0, 255), cv2.MARKER_CROSS, 10, 1)
        txt = "%s %.2fpx %.0fmm" % (_LABELS[i], item["err_px"][i], item["err3_mm"][i])
        tw = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.40, 1)[0][0]
        # 按圆心在板面象限放置标签，避免上排两个标签互相压住
        off_x = 14 if (centers[i] - c) @ u >= 0 else -tw - 14
        off_y = -13 if (centers[i] - c) @ v >= 0 else 21
        cv2.putText(canvas, txt, (int(lx + off_x), int(ly + off_y)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 255, 255), 1, cv2.LINE_AA)

    rms = np.sqrt(np.mean((centers - cam_l) ** 2)) * 1000
    misfit = np.median(np.abs((a[m, :3] - c) @ n)) if m.any() else 0.0
    _header(canvas, "%s | lidar board-plane view (u,v)" % item["bag"][-14:],
            "RMS %.2f px / %.2f mm  |  %d board points" % (item["rms_px"], item["rms3_mm"], int(m.sum())))
    _footer(canvas, "plane misfit %.3f m  axes: right=u up=v  frame: board center" % misfit)
    return canvas


def _panel_oblique(a, centers, item, T, K, D):
    """板面附近点云按相机外参斜视投影（暗背景 + 强度着色）。"""
    W, H = PANEL_W, PANEL_H
    canvas = np.full((H, W, 3), 12, np.uint8)
    m = board_point_mask(a[:, :3], centers, plane_th=0.06, margin=0.4)
    p = a[m]
    u, v, z = project(p[:, :3], T, K, D)
    ok = np.isfinite(u) & np.isfinite(v) & np.isfinite(z) & (z > 0) & \
         (u >= 0) & (u < W) & (v >= 0) & (v < H)
    _plot_points(canvas, u[ok], v[ok], _intensity_bgr(p[ok, 3]), radius=1)

    outline = _board_outline_segments(centers)
    ou, ov, _ = project(outline, T, K, D)
    valid = np.isfinite(ou) & np.isfinite(ov)
    for i in range(0, len(ou), 2):
        if valid[i] and valid[i + 1]:
            cv2.line(canvas, (int(ou[i]), int(ov[i])), (int(ou[i + 1]), int(ov[i + 1])),
                     (0, 255, 0), 2, cv2.LINE_AA)
    ring = _ring_segments(centers)
    ru, rv, _ = project(ring, T, K, D)
    valid = np.isfinite(ru) & np.isfinite(rv)
    for i in range(0, len(ru), 2):
        if valid[i] and valid[i + 1]:
            cv2.line(canvas, (int(ru[i]), int(rv[i])), (int(ru[i + 1]), int(rv[i + 1])),
                     (0, 170, 0), 1, cv2.LINE_AA)
    lu, lv, _ = project(centers, T, K, D)
    for i in range(4):
        if np.isfinite(lu[i]) and np.isfinite(lv[i]):
            cv2.drawMarker(canvas, (int(lu[i]), int(lv[i])), (255, 0, 255), cv2.MARKER_CROSS, 10, 1)
    _header(canvas, "%s | lidar cloud (oblique view)" % item["bag"][-14:],
            "points on board plane, intensity colored | camera viewpoint")
    _footer(canvas, "green: fitted board outline + hole rings | magenta: reprojected lidar centers")
    return canvas


def _panel_rgb(a, img, item, T, K, D, use_int, thr):
    """RGB 彩色点云：z-buffer + 低强度过滤，颜色取自对应图像像素。"""
    H, W = img.shape[:2]
    pts = a[:, :3].astype(float)
    inten = a[:, 3]
    u, v, z = project(pts, T, K, D)
    ok = np.isfinite(u) & np.isfinite(v) & np.isfinite(z) & (z > 0) & \
         (u >= 0) & (u < W) & (v >= 0) & (v < H)
    n_in = int(ok.sum())
    if use_int:
        ok &= inten >= thr
    n_after = int(ok.sum())
    n_filtered = n_in - n_after
    ui, vi, zz = u[ok].astype(int), v[ok].astype(int), z[ok]
    # 逐像素 z-buffer：只保留离相机最近的点取色，避免背景点抢走前景颜色
    pix = vi * W + ui
    order = np.lexsort((zz, pix))
    first = np.r_[True, pix[order][1:] != pix[order][:-1]]
    keep = order[first]
    ys, xs = vi[keep], ui[keep]
    colors = img[ys, xs]
    canvas = (img.astype(np.float32) * 0.38).astype(np.uint8)
    hh, ww = canvas.shape[:2]
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            yy = np.clip(ys + dy, 0, hh - 1)
            xx = np.clip(xs + dx, 0, ww - 1)
            canvas[yy, xx] = colors

    outline = _board_outline_segments(item["lidar"])
    ou, ov, _ = project(outline, T, K, D)
    for i in range(0, len(ou), 2):
        if np.isfinite(ou[i]) and np.isfinite(ov[i]) and np.isfinite(ou[i + 1]) and np.isfinite(ov[i + 1]):
            cv2.line(canvas, (int(ou[i]), int(ov[i])), (int(ou[i + 1]), int(ov[i + 1])),
                     (0, 255, 255), 2, cv2.LINE_AA)
    _header(canvas, "%s | RGB colored point cloud" % item["bag"][-14:],
            "all points, per-pixel z-buffer | intensity filter %s (thr %d)" %
            ("ON" if use_int else "OFF", thr))
    _footer(canvas, "colored %d px | low-intensity removed %d pts | board outline in yellow" %
            (len(keep), n_filtered))
    return canvas, dict(n_in_image=n_in, n_filtered=n_filtered, n_colored=int(len(keep)))


def _panel_reproj(img, item, T, K, D):
    """原图上的圆心重投影叠加。"""
    canvas = img.copy()
    for cp, pp, e in zip(item["cam_px"], item["proj_px"], item["err_px"]):
        cx, cy = int(cp[0]), int(cp[1])
        px, py = int(pp[0]), int(pp[1])
        cv2.circle(canvas, (cx, cy), 8, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.drawMarker(canvas, (px, py), (0, 0, 255), cv2.MARKER_CROSS, 10, 2)
        cv2.line(canvas, (cx, cy), (px, py), (255, 255, 0), 1, cv2.LINE_AA)
    _header(canvas, "%s | joint T + reproj RMS %.2f px" % (item["bag"][-14:], item["rms_px"]),
            "green: camera centers | magenta/red cross: projected lidar centers")
    _footer(canvas, "max err %.2f px  |  3D RMS %.2f mm" %
            (float(np.max(item["err_px"])), item["rms3_mm"]))
    return canvas


def generate_one(bag, use_int=None, thr=None):
    """生成单场景 2x2 复合图，返回 (png_path, stats)。"""
    use_int = USE_INTENSITY_FILTER if use_int is None else bool(use_int)
    thr = INTENSITY_MIN_DEFAULT if thr is None else float(thr)
    os.makedirs(OUT_DIR, exist_ok=True)
    r = load_result()
    item = next((x for x in evaluate(r, verbose=False) if x["bag"] == bag), None)
    if item is None:
        raise ValueError("标定结果中没有场景: " + bag)
    cloud = _sample(np.load(os.path.join(CFG.DATA_DIR, bag + "_cloud.npy")))
    img = cv2.imread(image_for(bag))
    if img is None:
        raise ValueError("找不到场景图像: " + bag)
    T = np.asarray(r["T_cam_lidar"], float)
    K = np.asarray(r["K"], float)
    D = np.asarray(r.get("D", [0, 0, 0, 0, 0]), float)
    centers = np.asarray(item["lidar"], float)

    p1 = _panel_plane(cloud, centers, item, T)
    p2 = _panel_oblique(cloud, centers, item, T, K, D)
    p3, rgb_stats = _panel_rgb(cloud, img, item, T, K, D, use_int, thr)
    p4 = _panel_reproj(img, item, T, K, D)
    h, w = p1.shape[:2]
    canvas = np.full((2 * h, 2 * w, 3), 32, np.uint8)
    canvas[:h, :w], canvas[:h, w:] = p1, p2
    canvas[h:, :w], canvas[h:, w:] = p3, p4
    cv2.line(canvas, (w, 0), (w, 2 * h), (80, 80, 80), 2)
    cv2.line(canvas, (0, h), (2 * w, h), (80, 80, 80), 2)

    path = os.path.join(OUT_DIR, "viz_%s.png" % bag)
    cv2.imwrite(path, canvas)
    stats = dict(bag=bag, file=os.path.basename(path), use_intensity=use_int,
                 intensity_min=thr, rms_px=round(float(item["rms_px"]), 3),
                 rms_mm=round(float(item["rms3_mm"]), 2),
                 n_points_sampled=int(len(cloud)), **rgb_stats)
    with open(os.path.join(OUT_DIR, "viz_%s.json" % bag), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    return path, stats


# ------------------------------ API ------------------------------

@bp.route("/api/viz_report", methods=["POST"])
def api_generate():
    if VIZ_JOB["running"]:
        return jsonify({"ok": False, "error": "可视化图片正在生成"}), 409
    data = request.get_json(force=True) or {}
    all_scenes = bool(data.get("all"))
    bag = (data.get("bag") or "").strip()
    if not all_scenes and not bag:
        return jsonify({"ok": False, "error": "请选择场景或生成全部"}), 400
    use_int = bool(data.get("use_intensity", USE_INTENSITY_FILTER))
    try:
        thr = float(data.get("intensity_min", INTENSITY_MIN_DEFAULT))
    except (TypeError, ValueError):
        thr = INTENSITY_MIN_DEFAULT
    VIZ_JOB.update(running=True, log=[], result=None, done=False, error=None)
    threading.Thread(target=_worker, args=(bag, all_scenes, use_int, thr), daemon=True).start()
    return jsonify({"ok": True})


def _worker(bag, all_scenes, use_int, thr):
    try:
        r = load_result()
        bags = [s["bag"] for s in r["scenes"]] if all_scenes else [bag]
        out = []
        for b in bags:
            _log("生成可视化图片: " + b)
            try:
                path, stats = generate_one(b, use_int, thr)
                out.append(stats)
                _log("✓ 已保存 " + os.path.basename(path))
            except Exception as e:
                _log("✗ %s 失败: %s" % (b, e))
        VIZ_JOB.update(running=False, done=True, result={"images": out},
                       error=None if out else "没有生成任何图片")
    except Exception as e:
        VIZ_JOB.update(running=False, done=True, error=str(e))


@bp.route("/api/viz_report_status")
def api_status():
    return jsonify({k: VIZ_JOB[k] for k in ("running", "log", "result", "done", "error")})


@bp.route("/api/viz_report_list")
def api_list():
    os.makedirs(OUT_DIR, exist_ok=True)
    items = []
    for p in sorted(glob.glob(os.path.join(OUT_DIR, "viz_*.png"))):
        name = os.path.basename(p)
        bag = name[4:-4]
        jp = os.path.join(OUT_DIR, "viz_%s.json" % bag)
        stats = {}
        if os.path.exists(jp):
            try:
                stats = json.load(open(jp, encoding="utf-8"))
            except Exception:
                pass
        items.append(dict(bag=bag, file=name,
                          mtime=os.path.getmtime(p),
                          size_kb=round(os.path.getsize(p) / 1024, 1),
                          stats=stats))
    return jsonify({"images": sorted(items, key=lambda x: x["mtime"], reverse=True)})


@bp.route("/api/viz_image/<path:name>")
def api_image(name):
    return send_from_directory(OUT_DIR, name)
