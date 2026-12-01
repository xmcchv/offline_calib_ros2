# -*- coding: utf-8 -*-
"""流水线第②步：bag 抽取、雷达 ROI 人工确认、相机-雷达外参标定 API。"""
import base64
import glob
import json
import os
import threading

import cv2
import numpy as np
from flask import Blueprint, jsonify, request, send_from_directory

import config as CFG
from auto_config import extract_intrinsics, detect_board, auto_roi, roi_seed
from calibration_pipeline import run_calibration, generate_overlays
from calibrate import image_for
from lidar_detect import detect as lidar_detect

from .scene_builder import b64
from .state import JOB, _apply_config, log

bp = Blueprint("extrinsic", __name__)


@bp.route("/api/auto_extract", methods=["POST"])
def api_auto_extract():
    """对选中的 bag 自动提取：内参 + ArUco + ROI，返回建议配置（不写文件）。"""
    data = request.get_json(force=True)
    bags = data.get("bags", [])
    out = dict(intrinsics=None, board=None, scenes={}, errors={})
    try:
        if bags:
            K, D, W, H, dm = extract_intrinsics(bags[0])
            out["intrinsics"] = dict(K=K, D=D, width=W, height=H, model=dm,
                                     source="config/intrinsics.json (棋盘格标定)")
    except Exception as e:
        out["errors"]["intrinsics"] = str(e)
    # 板几何是实物尺寸，不能猜，只返回当前值
    out["board"] = dict(marker_size=CFG.MARKER_SIZE,
                        delta_width_qr=CFG.DELTA_WIDTH_QR, delta_height_qr=CFG.DELTA_HEIGHT_QR,
                        delta_width_circ=CFG.DELTA_WIDTH_CIRC, delta_height_circ=CFG.DELTA_HEIGHT_CIRC,
                        circle_radius=CFG.CIRCLE_RADIUS, aruco_ids=CFG.ARUCO_IDS)
    for b in bags:
        try:
            fs = sorted(x for x in glob.glob(f"{CFG.DATA_DIR}/{b}_img_*.png")
                        if "_aruco" not in x)
            bd = detect_board(fs[0]) if fs else dict(ok=False, reason="not extracted")
            roi, info = auto_roi(f"{CFG.DATA_DIR}/{b}_cloud.npy") \
                if os.path.exists(f"{CFG.DATA_DIR}/{b}_cloud.npy") else (None, {"reason": "not extracted"})
            out["scenes"][b] = dict(board=bd, roi=roi, roi_info=info)
        except Exception as e:
            out["errors"][b] = str(e)
    return jsonify(out)


# ---------------- 雷达 ROI 人工确认：预览 + 检测 ----------------
def _roi_preview_png(cloud_path, roi, roi_auto, plane_hint, lid_centers, arr=None):
    """画点云俯视图(x-y)：高反点 + 自动ROI框 + 实际检测框 + 检测到的4孔心。

    返回 (png_bytes, view_info)；view_info 含坐标->像素映射，供前端叠加交互框用。
    arr 可选：已加载的点云数组，避免 API 重复 np.load。
    """
    a = np.load(cloud_path) if arr is None else arr
    pts, it = a[:, :3], a[:, 3]
    # 高反点（标定板白面/ArUco 反光），用于直观看到板子位置
    hi = pts[it > CFG.INTENSITY_TH]
    if len(hi) > 120000:
        hi = hi[np.linspace(0, len(hi) - 1, 120000).astype(int)]

    xmin, xmax, ymin, ymax, zmin, zmax = roi
    ra = roi_auto if roi_auto else roi
    # 视图范围：覆盖两个框并留边
    xs = [min(xmin, ra[0]), max(xmax, ra[1])]
    ys = [min(ymin, ra[2]), max(ymax, ra[3])]
    span = max(xs[1] - xs[0], ys[1] - ys[0], 1.0) * 1.25
    cx, cy = (xs[0] + xs[1]) / 2, (ys[0] + ys[1]) / 2
    vx0, vx1 = cx - span / 2, cx + span / 2
    vy0, vy1 = cy - span / 2, cy + span / 2
    S = 620
    pad = 34
    scale = (S - 2 * pad) / span

    def to_px(x, y):
        return (int(pad + (x - vx0) * scale), int(S - pad - (y - vy0) * scale))

    img = np.full((S, S, 3), 18, np.uint8)
    # 网格
    for gx in np.linspace(vx0, vx1, 11):
        p = to_px(gx, vy0)
        cv2.line(img, (p[0], pad // 2), (p[0], S - pad // 2), (40, 40, 40), 1)
    for gy in np.linspace(vy0, vy1, 11):
        p = to_px(vx0, gy)
        cv2.line(img, (pad // 2, p[1]), (S - pad // 2, p[1]), (40, 40, 40), 1)
    # 高反点
    if len(hi):
        sel = ((hi[:, 0] >= vx0) & (hi[:, 0] <= vx1) &
               (hi[:, 1] >= vy0) & (hi[:, 1] <= vy1))
        for x, y, _z in hi[sel]:
            cv2.circle(img, to_px(x, y), 1, (110, 110, 110), -1)
    # 自动 ROI 框（洋红，虚线感用细线）
    a0, a1 = to_px(ra[0], ra[3]), to_px(ra[1], ra[2])
    cv2.rectangle(img, a0, a1, (255, 0, 255), 2)
    # 实际检测框（青）
    r0, r1 = to_px(xmin, ymax), to_px(xmax, ymin)
    cv2.rectangle(img, r0, r1, (255, 200, 0), 2)
    # 检测到的孔心（绿）+ 编号
    if lid_centers is not None:
        for i, (x, y, _z) in enumerate(np.asarray(lid_centers, float)):
            p = to_px(x, y)
            cv2.circle(img, p, 7, (0, 220, 0), 2)
            cv2.putText(img, str(i), (p[0] + 9, p[1] - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 0), 1, cv2.LINE_AA)
    # 坐标标注
    cv2.putText(img, f"X {(vx0):.2f}..{(vx1):.2f} m", (pad, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.putText(img, f"Y {(vy0):.2f}..{(vy1):.2f} m", (pad, S - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.putText(img, "TOP VIEW  magenta=auto  cyan=used  green=holes", (pad, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (150, 150, 150), 1, cv2.LINE_AA)
    ok, buf = cv2.imencode(".png", img)
    view = dict(side=float(span), x0=float(vx0), y0=float(vy0),
                img_size=S, pad=pad, scale=float(scale))
    return base64.b64encode(buf.tobytes()).decode("ascii"), view


@bp.route("/api/roi_preview")
def api_roi_preview():
    """对单个 bag 生成 ROI 预览：自动 ROI + 圆孔检测 + 俯视图 + 3D 点云。

    自动 ROI 失败（如 bad normal）时不再直接报错：改用点云分位数给一个人工初始框，
    返回 ok=True / auto_ok=False，3D 框选界面照常打开供手动调整；只有用户点
    「确认并应用」才写入 ROI_DB。本接口本身不写任何配置。
    """
    bag = request.args.get("bag", "")
    cloud = f"{CFG.DATA_DIR}/{bag}_cloud.npy"
    if not os.path.exists(cloud):
        return jsonify(ok=False, reason=f"未抽取点云: {cloud}")
    a = np.load(cloud)
    roi_auto, info = auto_roi(cloud)
    auto_ok = roi_auto is not None
    auto_reason = "" if auto_ok else str(info.get("reason", "失败"))
    if auto_ok:
        peak = np.asarray(info["peak"])
        center = peak + np.array([0.37, 0.0, -0.34])
        hs = np.array([0.62, 1.05, 0.62])
        roi2 = (float(center[0] - hs[0]), float(center[0] + hs[0]),
                float(center[1] - hs[1]), float(center[1] + hs[1]),
                float(center[2] - hs[2]), float(center[2] + hs[2]))
        hint = (np.asarray(info["center"]), np.asarray(info["norm"]))
    else:
        roi2, info = roi_seed(arr=a)
        if roi2 is None:
            return jsonify(ok=False, reason="auto_roi: " + auto_reason +
                           "；人工初始框也失败: " + str(info.get("reason", "")))
        # 没有可靠法向，交给 lidar_detect 在人工框内自行拟合平面
        hint = None
    roi_ref = roi_auto if auto_ok else roi2
    lr = lidar_detect(cloud, roi2, plane_hint=hint)
    centers = lr.get("centers") if lr.get("ok") else None

    # 3D 框选视图用点云：高反点（白板/孔）优先保留，低反点均匀抽样，控制传输体积
    pts_all, it_all = a[:, :3], a[:, 3]
    hi_idx = np.where(it_all > CFG.INTENSITY_TH)[0]
    lo_idx = np.where(it_all <= CFG.INTENSITY_TH)[0]
    if len(hi_idx) > 40000:
        hi_idx = hi_idx[np.linspace(0, len(hi_idx) - 1, 40000).astype(int)]
    if len(lo_idx) > 20000:
        lo_idx = lo_idx[np.linspace(0, len(lo_idx) - 1, 20000).astype(int)]
    sel = np.concatenate([hi_idx, lo_idx])

    png, view = _roi_preview_png(cloud, roi2, roi_ref, hint, centers, arr=a)
    return jsonify(ok=True, bag=bag, roi=list(roi2), roi_auto=list(roi_ref),
                   roi_info=info, auto_ok=auto_ok, auto_reason=auto_reason,
                   plane_hint=None if hint is None else [hint[0].tolist(), hint[1].tolist()],
                   lidar_ok=bool(lr.get("ok")),
                   lidar_centers=None if centers is None else np.asarray(centers).round(4).tolist(),
                   lidar_reason=lr.get("reason", ""), image=png, view=view,
                   cloud_xyz=b64(pts_all[sel]), cloud_int=b64(it_all[sel]),
                   n_cloud=int(len(sel)), intensity_th=float(CFG.INTENSITY_TH))


# ---------------- 抽取 bag ----------------
@bp.route("/api/extract", methods=["POST"])
def api_extract():
    data = request.get_json(force=True)
    bags = data.get("bags", [])
    bag_root = data.get("bag_root") or None
    # 前端可显式传 bag_root；同步到进程配置，保证抽取与后续标定用同一路径
    if bag_root:
        try:
            CFG.set_bag_root(bag_root)
        except Exception as e:
            return jsonify({"ok": False, "error": str(e)}), 400
    from bag_extract import list_bag_topics, topic_candidates
    it = str(data.get("img_topic") or CFG.IMG_TOPIC).strip()
    pt = str(data.get("pc_topic") or CFG.PC_TOPIC).strip()
    if not it or not pt:
        return jsonify({"ok": False, "error": "图像话题和点云话题都不能为空，请先在「话题确认」中填写"}), 400
    # 抽取前硬校验：话题必须真实存在于每个选中 bag，不再静默改用别的话题。
    bad = []
    for b in bags:
        try:
            names = [t["topic"] for t in list_bag_topics(b, bag_root=CFG.BAG_ROOT)]
        except Exception as e:
            bad.append(f"{b}: 读取话题失败 {e}")
            continue
        miss = []
        if it not in names:
            miss.append(f"图像 {it}（候选 {topic_candidates(names, 'image') or '无'}）")
        if pt not in names:
            miss.append(f"点云 {pt}（候选 {topic_candidates(names, 'cloud') or '无'}）")
        if miss:
            bad.append(f"{b}: " + "；".join(miss))
    if bad:
        return jsonify({"ok": False,
                        "error": "话题未确认，未开始抽取。请在「选择 Bag 场景 → 话题确认」中调整："
                                 + " | ".join(bad)}), 400
    CFG.set_topics(it, pt)  # 人工确认的话题写入 settings.json，重启后仍生效
    t = threading.Thread(target=_extract_worker,
                         args=(bags, CFG.BAG_ROOT, it, pt), daemon=True)
    t.start()
    return jsonify({"ok": True,
                    "msg": f"started extracting {len(bags)} bags from {CFG.BAG_ROOT} "
                           f"(image={it}, cloud={pt})"})


def _extract_worker(bags, bag_root=None, img_topic=None, pc_topic=None):
    JOB.update(running=True, done=False, log=[], progress=0, total=len(bags), error=None)
    from bag_extract import process_bag
    root = bag_root or CFG.BAG_ROOT
    it = img_topic or CFG.IMG_TOPIC
    pt = pc_topic or CFG.PC_TOPIC
    log(f"图像话题: {it}  点云话题: {pt}  （人工确认，未自动切换）")
    n_ok = 0
    for i, b in enumerate(bags):
        try:
            res = process_bag(b, bag_root=root, img_topic=it, pc_topic=pt, log_cb=log)
            if res and res.get("ok"):
                n_ok += 1
                log(f"  <span class='ok'>[{i+1}/{len(bags)}] {b} 完成："
                    f"{res.get('n_images', 0)} 图 / {res.get('n_cloud', 0)} 帧点云 / "
                    f"{res.get('n_paired', 0)} 配对帧</span>")
            else:
                reason = (res or {}).get("reason", "未知原因")
                log(f"  <span class='er'>[{i+1}/{len(bags)}] {b} 失败：{reason}</span>")
        except Exception as e:
            log(f"  <span class='er'>[{i+1}/{len(bags)}] {b} 异常：{e}</span>")
        JOB["progress"] = i + 1
    JOB["running"] = False
    JOB["done"] = True
    JOB["error"] = None if n_ok == len(bags) else f"成功 {n_ok}/{len(bags)}"
    log(f"抽取结束：成功 {n_ok}/{len(bags)}"
        + ("（全部失败，请检查话题名与 bag 实际话题）" if n_ok == 0 else ""))


# ---------------- 标定 ----------------
@bp.route("/api/calibrate", methods=["POST"])
def api_calibrate():
    data = request.get_json(force=True)
    bags = data.get("bags", [])
    cfg = data.get("config", {})
    t = threading.Thread(target=_calib_worker, args=(bags, cfg), daemon=True)
    t.start()
    return jsonify({"ok": True, "msg": f"started calibration on {len(bags)} bags"})


def _calib_worker(bags, cfg):
    JOB.update(running=True, done=False, log=[], result=None,
               progress=0, total=len(bags))
    try:
        # 持久化 GUI 编辑的配置（进程内应用由 run_calibration 统一完成）
        if cfg.get("geometry"):
            CFG.apply_geometry(cfg["geometry"], persist=True)
        if cfg.get("K_BAG") and cfg.get("D_BAG"):
            CFG.set_intrinsics(cfg["K_BAG"], cfg["D_BAG"])
        if cfg.get("ROI_DB") is not None:
            CFG.set_roi_db(cfg["ROI_DB"])

        # GUI 与 CLI 走同一份标定/保存/叠加图流程
        result = run_calibration(bags, cfg=cfg, log_cb=log, save=True)
        JOB["result"] = result
        _gen_overlays(result)
    except Exception as e:
        import traceback
        log("ERROR: " + str(e))
        log(traceback.format_exc())
    finally:
        JOB["running"] = False
        JOB["done"] = True
        JOB["progress"] = JOB["total"]


def _gen_overlays(result):
    """为每场景生成重投影叠加图（共用实现）。"""
    try:
        generate_overlays(result, log_cb=log)
    except Exception as e:
        import traceback
        log(f"叠加图生成失败: {e}")
        log(traceback.format_exc())


@bp.route("/api/status")
def api_status():
    return jsonify(JOB)


@bp.route("/api/result")
def api_result():
    p = CFG.CALIB_JSON
    if os.path.exists(p):
        result = json.load(open(p, encoding="utf-8"))
        # 与 3D 平移 RMSE 并列，附加"投影回图像"的像素重投影误差。
        # calibration.json 本身不写入该字段，避免影响其它读取方。
        try:
            from validate import evaluate
            evals = evaluate(result, verbose=False)
            all_px = np.concatenate([e["err_px"] for e in evals]) if evals else np.array([])
            result["reproj"] = {
                "rms_px": float(np.sqrt(np.mean(all_px ** 2))) if all_px.size else None,
                "max_px": float(np.max(all_px)) if all_px.size else None,
                "n_pairs": int(all_px.size),
                "per_scene": {e["bag"]: float(e["rms_px"]) for e in evals},
            }
        except Exception as e:
            result["reproj"] = None
            log(f"像素重投影误差计算失败: {e}")
        return jsonify(result)
    return jsonify(None)


@bp.route("/api/quality")
def api_quality():
    """标定质量诊断：优先读报告文件，缺失时用当前结果现算。"""
    if os.path.exists(CFG.QUALITY_JSON):
        try:
            with open(CFG.QUALITY_JSON, encoding="utf-8") as f:
                return jsonify(json.load(f))
        except Exception:
            pass
    try:
        from calibration_quality import diagnose
        from validate import load_result
        r = load_result()
        if not r:
            return jsonify(None)
        return jsonify(diagnose(r, n_boot=200))
    except Exception as e:
        return jsonify(dict(ok=False, reason=str(e))), 500


@bp.route("/api/quality_poses")
def api_quality_poses():
    """质量诊断三维视图的数据源：多场景标定板位姿 + 法向夹角 + 诊断摘要。

    与 /api/quality 的区别：这里输出每块板的 4 个圆心点与板面法向，供前端在
    统一坐标系（雷达系或相机系）中渲染，直观看到「视角集中导致外参退化」。
    法向在相机系用 calibration_quality._plane_normal 计算，与质量报告一致；
    雷达系法向由 R_cam_lidar^T 旋转而来，因此两个视图的夹角完全相同。
    """
    if not os.path.exists(CFG.CALIB_JSON):
        return jsonify(ok=False, reason="尚无外参标定结果，请先完成标定")
    try:
        with open(CFG.CALIB_JSON, encoding="utf-8") as f:
            result = json.load(f)
    except Exception as e:
        return jsonify(ok=False, reason=f"读取标定结果失败: {e}")
    raw_scenes = result.get("scenes") or []
    if len(raw_scenes) < 2:
        return jsonify(ok=False, reason="至少需要 2 个场景才能诊断视角覆盖")
    try:
        T = np.asarray(result["T_cam_lidar"], float)
        R = T[:3, :3]
        from calibration_quality import _plane_normal
        items, normals = [], []
        for sc in raw_scenes:
            cam = np.asarray(sc.get("camera") or [], float)
            lid = np.asarray(sc.get("lidar") or [], float)
            if len(cam) < 3 or len(lid) < 3:
                continue
            cam = cam[:4]
            lid = lid[:4]
            n_cam = _plane_normal(cam)
            normals.append(n_cam)
            items.append(dict(
                bag=sc.get("bag", ""),
                lidar=[[float(x) for x in p] for p in lid],
                camera=[[float(x) for x in p] for p in cam],
                camera_px=[[float(x) for x in p] for p in (sc.get("camera_px") or [])],
                rmse_m=float(sc.get("rmse_m", 0.0)),
                center_lidar=[float(x) for x in lid.mean(0)],
                center_camera=[float(x) for x in cam.mean(0)],
                normal_camera=[float(x) for x in n_cam],
                normal_lidar=[float(x) for x in (R.T @ n_cam)],
            ))
        if len(items) < 2:
            return jsonify(ok=False, reason="有效标定板位姿不足 2 个")
        pairwise = []
        for i in range(len(normals)):
            for j in range(i + 1, len(normals)):
                cos = float(np.clip(np.dot(normals[i], normals[j]), -1, 1))
                a = float(np.degrees(np.arccos(cos)))
                pairwise.append(dict(i=i, j=j, angle_deg=round(a, 2)))
                items[i].setdefault("_angles", []).append(a)
                items[j].setdefault("_angles", []).append(a)
        for it in items:
            angles = it.pop("_angles", [])
            it["min_angle_deg"] = round(float(min(angles)), 2) if angles else None
    except Exception as e:
        return jsonify(ok=False, reason=f"计算板位姿失败: {e}")

    quality = None
    if os.path.exists(CFG.QUALITY_JSON):
        try:
            with open(CFG.QUALITY_JSON, encoding="utf-8") as f:
                quality = json.load(f)
        except Exception:
            pass
    if not quality:
        try:
            from calibration_quality import diagnose
            quality = diagnose(result, n_boot=100)
        except Exception:
            pass
    return jsonify(ok=True, scenes=items, pairwise=pairwise,
                   T_cam_lidar=T.tolist(), K=result.get("K"),
                   quality=quality, source=os.path.basename(CFG.CALIB_JSON))


@bp.route("/api/overlay/<bag>")
def api_overlay(bag):
    return send_from_directory(CFG.OUT_DIR, f"overlay_{bag}.png")


@bp.route("/api/image/<bag>")
def api_image(bag):
    f = image_for(bag)
    if f:
        return send_from_directory(os.path.dirname(f), os.path.basename(f))
    return "", 404
