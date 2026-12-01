# -*- coding: utf-8 -*-
"""流水线第②步的第三种标定模式：棋盘格平面约束外参标定 API。

与圆孔法并存、互不覆盖：
  - 圆孔法结果 → config/calibration.json
  - 本方法结果 → config/calibration_chessboard.json

交互流程（GUI）：
  选 bag → 在 3D 点云视图点选板面（球邻域 PCA 拟合） → 对配对图像检测棋盘格角点
  → 多视角确认 → 联合求解 → 结果可比对/采用。
本模块采集的视角临时存在进程内 CB_EXT_SCENES，不写配置；只有 solve 保存结果。
"""
import base64
import glob
import json
import os
import threading

import numpy as np
from flask import Blueprint, jsonify, request, send_from_directory

import chessboard_extrinsic as CBE
import chessboard_calib as CBC
import config as CFG
from .scene_builder import b64
from .state import WEB_3D_DIR

bp = Blueprint("chessboard_ext", __name__)

# 进程内采集的视角列表（每项见 chessboard_extrinsic.solve_extrinsic 的 scene dict）
CB_EXT_SCENES = []
CB_EXT_JOB = dict(running=False, log=[], result=None, done=False, error=None)


def _log(msg):
    CB_EXT_JOB["log"].append(str(msg))
    if len(CB_EXT_JOB["log"]) > 300:
        CB_EXT_JOB["log"] = CB_EXT_JOB["log"][-300:]


def _cloud_path(bag):
    return os.path.join(CFG.DATA_DIR, f"{bag}_cloud.npy")


def _images(bag):
    return sorted(f for f in glob.glob(os.path.join(CFG.DATA_DIR, f"{bag}_img_*.png"))
                  if "_aruco" not in f)


@bp.route("/view_chessboard3d")
def view_chessboard3d():
    """棋盘格点选板面专用 3D 页。"""
    return send_from_directory(WEB_3D_DIR, "chessboard_pick.html")


@bp.route("/api/cb_ext/status")
def api_status():
    mb = CFG.load_method_b_config()
    return jsonify(dict(
        scenes=[{k: s[k] for k in ("bag", "image", "n_used", "err_px", "plane_rms_m")
                 if k in s} for s in CB_EXT_SCENES],
        job=CB_EXT_JOB,
        result=CBE.load_result(),
        K=mb["K"], D=mb["D"], pattern=mb["pattern"], square_m=mb["square_m"],
        config_saved=mb["saved"],
        # 供对照：方法 A 当前生效内参（方法 B 不读它）
        method_a_K=CFG.K_BAG, method_a_D=CFG.D_BAG,
    ))


@bp.route("/api/cb_ext/config", methods=["GET", "POST"])
def api_config_method_b():
    """方法 B 独立配置：读写 settings.json 的 method_b 区块，与方法 A 隔离。"""
    if request.method == "POST":
        data = request.get_json(force=True) or {}
        if data.get("reset"):
            s = CFG.load_settings()
            s.pop("method_b", None)
            with open(CFG.SETTINGS_JSON, "w", encoding="utf-8") as f:
                json.dump(s, f, indent=2, ensure_ascii=False)
            _log("方法 B 配置已恢复默认（清除 settings.json: method_b）")
            return jsonify(ok=True, **CFG.load_method_b_config())
        K = data.get("K")
        D = data.get("D")
        if K is not None:
            try:
                arr = np.asarray(K, float)
                if arr.shape != (3, 3):
                    return jsonify(ok=False, reason="K 必须是 3×3")
                K = arr.tolist()
            except Exception as e:
                return jsonify(ok=False, reason=f"K 格式错误: {e}")
        if D is not None:
            try:
                D = [float(x) for x in D]
            except Exception as e:
                return jsonify(ok=False, reason=f"D 格式错误: {e}")
        pat = data.get("pattern")
        if pat is not None:
            try:
                pat = [int(x) for x in pat]
                if len(pat) != 2:
                    return jsonify(ok=False, reason="pattern 必须是 [列数, 行数]")
            except Exception as e:
                return jsonify(ok=False, reason=f"pattern 格式错误: {e}")
        mb = CFG.set_method_b_config(dict(K=K, D=D, pattern=pat,
                                          square_m=data.get("square_m")))
        _log("方法 B 配置已保存（settings.json: method_b）")
        return jsonify(ok=True, **mb)
    return jsonify(ok=True, **CFG.load_method_b_config())


@bp.route("/api/cb_ext/bags")
def api_bags():
    """列出已抽取点云且有图像的 bag，供点选页下拉。"""
    out = []
    for p in sorted(glob.glob(os.path.join(CFG.DATA_DIR, "*_cloud.npy"))):
        bag = os.path.basename(p)[:-len("_cloud.npy")]
        imgs = _images(bag)
        if imgs:
            out.append(dict(bag=bag, n_images=len(imgs), n_cloud=int(
                np.load(p, mmap_mode="r").shape[0])))
    return jsonify(dict(bags=out))


@bp.route("/api/cb_ext/scene_data", methods=["POST"])
def api_scene_data():
    """给 3D 点选页提供降采样点云（xyz + intensity），不做 ROI 裁剪。"""
    data = request.get_json(force=True) or {}
    bag = data.get("bag", "")
    path = _cloud_path(bag)
    if not os.path.exists(path):
        return jsonify(ok=False, reason=f"未抽取点云: {path}")
    max_pts = int(data.get("max_points", 120000))
    a = np.load(path)
    pts, it = a[:, :3], a[:, 3]
    if len(pts) > max_pts:
        idx = np.linspace(0, len(pts) - 1, max_pts).astype(int)
        pts, it = pts[idx], it[idx]
    return jsonify(ok=True, bag=bag,
                   cloud_xyz=b64(pts.astype(np.float32)),
                   cloud_int=b64(it.astype(np.float32)),
                   n_cloud=int(len(pts)),
                   intensity_th=float(CFG.INTENSITY_TH))


@bp.route("/api/cb_ext/pick_plane", methods=["POST"])
def api_pick_plane():
    """给定雷达系球心+半径，球邻域 PCA 拟合板面，返回法向/中心/点集。

    body: bag, center=[x,y,z], radius=0.3, dist_th=0.05, max_points=4000
    返回 normal / plane_center / rms_m / n_used / cloud_xyz(提取点，供高亮)。
    """
    data = request.get_json(force=True) or {}
    bag = data.get("bag", "")
    path = _cloud_path(bag)
    if not os.path.exists(path):
        return jsonify(ok=False, reason=f"未抽取点云: {path}")
    ctr = np.asarray(data.get("center"), float).ravel()
    if ctr.shape != (3,):
        return jsonify(ok=False, reason="center 必须是 [x,y,z]")
    radius = float(data.get("radius", 0.30))
    dist_th = float(data.get("dist_th", 0.05))
    max_pts = int(data.get("max_points", 4000))
    a = np.load(path)
    pts, it = a[:, :3].astype(float), a[:, 3]
    d = np.linalg.norm(pts - ctr, axis=1)
    idx = np.where(d <= radius)[0]
    if len(idx) > max_pts:
        # 高反优先 + 均匀抽样，避免全是低反背景点
        hi = idx[it[idx] > CFG.INTENSITY_TH]
        lo = idx[it[idx] <= CFG.INTENSITY_TH]
        if len(hi) > max_pts // 2:
            hi = hi[np.linspace(0, len(hi) - 1, max_pts // 2).astype(int)]
        if len(lo) > max_pts - len(hi):
            lo = lo[np.linspace(0, len(lo) - 1, max_pts - len(hi)).astype(int)]
        idx = np.concatenate([hi, lo])
    sel = pts[idx]
    try:
        c, n, rms, nused = CBE.fit_plane(sel)
    except Exception as e:
        return jsonify(ok=False, reason=str(e))
    # 平面内点（剔除离群）
    dd = np.abs((sel - c) @ n)
    inlier = dd <= max(dist_th, 3 * rms)
    plane_pts = sel[inlier]
    if len(plane_pts) >= 6:
        c, n, rms, nused = CBE.fit_plane(plane_pts)
        plane_pts = plane_pts[np.abs((plane_pts - c) @ n) <= max(dist_th, 3 * rms)]
    n = CBE.orient_normal_towards(n, np.zeros(3))
    return jsonify(ok=True, bag=bag,
                   normal=n.round(6).tolist(), plane_center=c.round(6).tolist(),
                   rms_m=round(float(rms), 6), n_used=int(len(plane_pts)),
                   n_candidate=int(len(sel)), radius=radius,
                   cloud_xyz=b64(plane_pts.astype(np.float32)))


@bp.route("/api/cb_ext/pick_image", methods=["POST"])
def api_pick_image():
    """对配对图像检测棋盘格角点 + solvePnP，返回 board 在相机系的位姿。"""
    data = request.get_json(force=True) or {}
    bag = data.get("bag", "")
    imgs = _images(bag)
    if not imgs:
        return jsonify(ok=False, reason=f"{bag} 无配对图像")
    idx = int(data.get("image_index", 0))
    idx = max(0, min(idx, len(imgs) - 1))
    # 方法 B 自己的配置：K/D/pattern/square 都从 method_b 取，不受方法 A 的 K/D 影响。
    # 请求体里显式传的值优先（供点选页用当前界面配置），否则用已保存的配置。
    mb = CFG.load_method_b_config()
    pat = data.get("pattern") or mb["pattern"]
    sq = data.get("square_m")
    sq = float(sq) if sq is not None else float(mb["square_m"])
    K = data.get("K") or mb["K"]
    D = data.get("D") or mb["D"]
    r = CBC.detect_board_pose(imgs[idx], K, D, pat, sq)
    r["image_index"] = idx
    r["image_path"] = imgs[idx]
    return jsonify(r)


@bp.route("/api/cb_ext/add_scene", methods=["POST"])
def api_add_scene():
    """添加一个已确认视角（前端把 pick_plane + pick_image 的结果合并提交）。"""
    data = request.get_json(force=True) or {}
    need = ("bag", "n_cam", "p_cam", "n_lidar", "lidar_points")
    miss = [k for k in need if data.get(k) is None]
    if miss:
        return jsonify(ok=False, reason=f"缺少字段: {miss}")
    sc = dict(
        bag=data["bag"], image=data.get("image", ""),
        n_cam=np.asarray(data["n_cam"], float).ravel().tolist(),
        p_cam=np.asarray(data["p_cam"], float).ravel().tolist(),
        n_lidar=np.asarray(data["n_lidar"], float).ravel().tolist(),
        lidar_points=np.asarray(data["lidar_points"], float).reshape(-1, 3).tolist(),
        err_px=float(data.get("err_px", 0.0)),
        plane_rms_m=float(data.get("plane_rms_m", 0.0)),
    )
    CB_EXT_SCENES.append(sc)
    return jsonify(ok=True, n_scenes=len(CB_EXT_SCENES))


@bp.route("/api/cb_ext/remove_scene", methods=["POST"])
def api_remove_scene():
    data = request.get_json(force=True) or {}
    idx = int(data.get("index", -1))
    if 0 <= idx < len(CB_EXT_SCENES):
        CB_EXT_SCENES.pop(idx)
    return jsonify(ok=True, n_scenes=len(CB_EXT_SCENES))


@bp.route("/api/cb_ext/reset", methods=["POST"])
def api_reset():
    CB_EXT_SCENES.clear()
    return jsonify(ok=True, n_scenes=0)


@bp.route("/api/cb_ext/solve", methods=["POST"])
def api_solve():
    """联合求解外参；异步线程避免大场景卡顿。"""
    if CB_EXT_JOB["running"]:
        return jsonify(ok=False, reason="求解进行中")
    if len(CB_EXT_SCENES) < 3:
        return jsonify(ok=False, reason=f"视角不足: {len(CB_EXT_SCENES)} < 3")
    CB_EXT_JOB.update(running=True, log=[], result=None, done=False, error=None)

    def worker():
        try:
            _log(f"棋盘格平面配准：{len(CB_EXT_SCENES)} 个视角")
            res = CBE.solve_extrinsic(CB_EXT_SCENES, verbose=False)
            if not res["ok"]:
                raise RuntimeError(res["reason"])
            _log(f"点到平面 RMS={res['rmse_m']*1000:.2f} mm")
            if res.get("degeneracy"):
                _log(res["degeneracy"])
            path = CBE.save_result(res)
            _log(f"已保存 {path}")
            CB_EXT_JOB["result"] = res
            CB_EXT_JOB["done"] = True
        except Exception as e:
            import traceback
            CB_EXT_JOB["error"] = str(e)
            _log("ERROR: " + str(e))
            _log(traceback.format_exc())
        finally:
            CB_EXT_JOB["running"] = False

    threading.Thread(target=worker, daemon=True).start()
    return jsonify(ok=True)


@bp.route("/api/cb_ext/result")
def api_result():
    return jsonify(dict(result=CBE.load_result(), job=CB_EXT_JOB))


@bp.route("/api/cb_ext/adopt", methods=["POST"])
def api_adopt():
    """把棋盘格外参采用为正式外参（写 calibration.json），原文件先备份。

    下游（3D 可视化 / RGB 映射 / 重投影校验）都读 calibration.json，
    故采用时只替换 T/R/P/rmse/n_pairs 并打标 source，保留 K/D/scenes/factory_T。
    """
    res = CBE.load_result()
    if not res or not res.get("ok"):
        return jsonify(ok=False, reason="尚无棋盘格外参结果")
    if not os.path.exists(CFG.CALIB_JSON):
        return jsonify(ok=False, reason="尚无正式外参 calibration.json 可供合并")
    with open(CFG.CALIB_JSON, encoding="utf-8") as f:
        calib = json.load(f)
    backup = os.path.join(CFG.CONFIG_DIR, "calibration_before_chessboard.json")
    if not os.path.exists(backup):
        with open(backup, "w", encoding="utf-8") as f:
            json.dump(calib, f, indent=2, ensure_ascii=False)
    t = np.asarray(res["T"], float)
    n_pairs = sum(int(s.get("n_used", 0)) for s in res.get("per_scene", []))
    calib.update(T_cam_lidar=t.tolist(), R=t[:3, :3].tolist(), P=t[:3, 3].tolist(),
                 rmse_m=float(res["rmse_m"]), n_pairs=n_pairs,
                 source="chessboard-plane (calibration_chessboard.json adopted)")
    with open(CFG.CALIB_JSON, "w", encoding="utf-8") as f:
        json.dump(calib, f, indent=2, ensure_ascii=False)
    return jsonify(ok=True, backup=backup, T=t.tolist())
