"""配置自动提取 + 全自动标定（ROS2 版）。

内参取自 config/intrinsics.json（第①步棋盘格标定结果），经 CFG.K_BAG/D_BAG 动态读取，
GUI「应用内参」后本模块立即使用新值；相机圆心投影调用 validate.project_cam（含畸变）。
"""
import glob
import itertools
import os

import cv2
import numpy as np

import config as CFG
# 只导入不随 GUI 修改的路径常量；所有可变配置统一走 CFG.* 动态读取，
# 避免 `from config import X` 在 import 时固化值导致 GUI 改配置无效。
from config import ROOT, DATA_DIR, OUT_DIR, CALIB_AUTO_JSON

ARUCO_DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)


# ---------- 1) 内参：从第①步标定结果 config/intrinsics.json ----------
def extract_intrinsics(bag=None):
    """返回 (K 3x3 list, D list, W, H, distortion_model)。bag 参数忽略。

    每次调用都重新读 config/intrinsics.json，保证第①步重新标定后自动提取配置立即用新结果，
    不受 settings.json 里旧 K/D 的影响。
    """
    K, D, W, H = CFG.load_intrinsics()
    return K, D, W, H, "plumb_bob"


# ---------- 2) 从图像检测标定板 ----------
def detect_board(image_path):
    img = cv2.imread(image_path)
    if img is None:
        return dict(ok=False, reason="cannot read image")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    p = cv2.aruco.DetectorParameters()
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    det = cv2.aruco.ArucoDetector(ARUCO_DICT, p)
    corners, ids, _ = det.detectMarkers(gray)
    if ids is None or len(ids) < 2:
        return dict(ok=False, reason=f"only {0 if ids is None else len(ids)} markers",
                    ids=[] if ids is None else ids.ravel().tolist())
    pts = np.vstack([c.reshape(4, 2) for c in corners])
    x0, y0 = pts.min(0).astype(int); x1, y1 = pts.max(0).astype(int)
    H, W = gray.shape
    return dict(ok=True, ids=ids.ravel().tolist(), n=len(ids),
                pixel_bbox=[int(x0), int(y0), int(x1), int(y1)],
                image_size=[W, H],
                corners=[c.reshape(4, 2).tolist() for c in corners])


def board_geometry_from_config():
    return dict(marker_size=CFG.MARKER_SIZE,
                delta_width_qr=CFG.DELTA_WIDTH_QR,
                delta_height_qr=CFG.DELTA_HEIGHT_QR,
                delta_width_circ=CFG.DELTA_WIDTH_CIRC,
                delta_height_circ=CFG.DELTA_HEIGHT_CIRC,
                circle_radius=CFG.CIRCLE_RADIUS, aruco_ids=list(CFG.ARUCO_IDS))


# ---------- 3) 自动 ROI ----------
def _voxel(points, leaf):
    keys = np.floor(points / leaf).astype(np.int64)
    _, inv = np.unique(keys, axis=0, return_inverse=True)
    keep = np.zeros(len(points), bool)
    keep[np.unique(inv, return_index=True)[1]] = True
    return points[keep]


def fit_plane_strict(pts, thresh=0.012):
    for _ in range(3):
        c = pts.mean(0)
        _, _, vh = np.linalg.svd(pts - c, full_matrices=False)
        n = vh[-1]
        pts = pts[np.abs((pts - c) @ n) < thresh]
    return c, n / np.linalg.norm(n), pts


def fit_plane_local(pts):
    for _ in range(3):
        c = pts.mean(0)
        _, _, vh = np.linalg.svd(pts - c, full_matrices=False)
        n = vh[-1]
        pts = pts[np.abs((pts - c) @ n) < 0.03]
    return c, n / np.linalg.norm(n), pts


def auto_roi(cloud_path, intensity_th=None, margin=0.15, leaf=0.1,
             verbose=False, x_range=(0.5, 5.0), z_range=(-0.6, 2.2)):
    """从累计点云自动框定标定板 ROI=(xmin,xmax,ymin,ymax,zmin,zmax)。"""
    intensity_th = CFG.INTENSITY_TH if intensity_th is None else intensity_th
    a = np.load(cloud_path)
    pts = a[:, :3].astype(float)
    it = a[:, 3]
    hi = pts[it > intensity_th]
    sel = ((hi[:, 0] > x_range[0]) & (hi[:, 0] < x_range[1]) &
           (hi[:, 2] > z_range[0]) & (hi[:, 2] < z_range[1]))
    h = hi[sel]
    if verbose:
        print(f"  高反点(int>{intensity_th}): {len(hi)} -> 前方筛选 {len(h)}")
    if len(h) < 300:
        return None, dict(reason="too few candidate points")

    keys = np.floor(h / leaf).astype(np.int64)
    uq, inv, cnt = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    peak_idx = int(np.argmax(cnt))
    peak = uq[peak_idx] * leaf + leaf / 2.0
    if verbose:
        print(f"  密度峰值中心 {peak.round(2)} (峰值格 {cnt[peak_idx]} 点)")

    near = h[np.linalg.norm(h - peak, axis=1) < 1.0]
    if len(near) < 100:
        return None, dict(reason="too few points near peak")
    c, n, plane = fit_plane_strict(near)
    # 板面可以朝任意主轴（本数据集实测朝 +y，n≈[0.07,0.93,-0.36]），
    # 不能假设法向一定沿 +x；把最大分量翻正即可，后续 rot_n_to_z 支持任意朝向。
    k = int(np.argmax(np.abs(n)))
    if n[k] < 0:
        n = -n
    if np.max(np.abs(n)) < 0.5:
        return None, dict(reason=f"bad normal {n.round(2)}")

    dplane = np.abs((h - c) @ n)
    dpeak = np.linalg.norm(h - peak, axis=1)
    inl = h[(dplane < 0.04) & (dpeak < 1.1)]
    if len(inl) < 300:
        return None, dict(reason="too few board inliers")
    lo, hi_b = inl.min(0), inl.max(0)
    m = np.array([margin, margin, margin])
    roi = (float(lo[0] - m[0]), float(hi_b[0] + m[0]),
           float(lo[1] - m[1]), float(hi_b[1] + m[1]),
           float(lo[2] - m[2]), float(hi_b[2] + m[2]))
    info = dict(norm=n.round(3).tolist(), n_inliers=len(inl),
                center=c.round(3).tolist(), span=(hi_b - lo).round(3).tolist(),
                peak=peak.round(3).tolist())
    if verbose:
        print(f"  板面法向 {info['norm']} 内点 {len(inl)} 尺寸 {info['span']} -> ROI {tuple(round(x,2) for x in roi)}")
    return roi, info


def roi_seed(cloud_path=None, arr=None, intensity_th=None, leaf=0.1):
    """auto_roi 失败时给人工调整的初始框：以高反点密度峰值为中心取板大小粗框。

    同样用体素密度找峰值（不做法向检验，所以 bad normal 也能出框），
    再取峰值 1m 邻域点的分位数包围盒加边距。只作为 GUI 3D 框选的起点；
    用户确认后的 ROI 才参与标定。arr 可直接传已加载的 (N,>=4) 数组避免重复读盘。
    """
    a = arr if arr is not None else np.load(cloud_path)
    if a is None or len(a) == 0:
        return None, dict(reason="empty cloud")
    pts, it = a[:, :3].astype(float), a[:, 3]
    th = CFG.INTENSITY_TH if intensity_th is None else intensity_th
    front = ((pts[:, 0] > 0.5) & (pts[:, 0] < 5.0) &
             (pts[:, 2] > -0.6) & (pts[:, 2] < 2.2))
    hi = pts[front & (it > th)]
    if len(hi) < 100:
        hi = pts[front]
    if len(hi) < 100:
        hi = pts
    if len(hi) < 50:
        return None, dict(reason="too few candidate points")
    keys = np.floor(hi / leaf).astype(np.int64)
    _uq, inv, cnt = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    peak = (_uq[int(np.argmax(cnt))] * leaf + leaf / 2.0)
    near = hi[np.linalg.norm(hi - peak, axis=1) < 1.0]
    if len(near) < 100:
        near = hi
    lo, up = np.percentile(near, 2, axis=0), np.percentile(near, 98, axis=0)
    ctr = (lo + up) / 2.0
    span = np.maximum(up - lo, np.array([0.6, 0.6, 0.6]))
    m = 0.20
    roi = (float(ctr[0] - span[0] / 2 - m), float(ctr[0] + span[0] / 2 + m),
           float(ctr[1] - span[1] / 2 - m), float(ctr[1] + span[1] / 2 + m),
           float(ctr[2] - span[2] / 2 - m), float(ctr[2] + span[2] / 2 + m))
    info = dict(center=ctr.round(3).tolist(), span=span.round(3).tolist(),
                peak=peak.round(3).tolist(), n_inliers=int(len(near)),
                n_candidates=int(len(hi)), seed_source="高反密度峰值邻域")
    return roi, info


# ====================================================================
# 全自动检测 + 标定
# ====================================================================
PEAK_TO_CENTER = np.array([0.37, 0.0, -0.34])
ROI_HALF_SIZE = np.array([0.62, 1.05, 0.62])


def match_centers(lid, cam):
    """4 个圆孔没有 ID，几何排序在板面朝 y/z 时可能镜像；枚举对应取刚体 RMSE 最小。"""
    from calibrate import svd_rigid
    lid, cam = np.asarray(lid, float), np.asarray(cam, float)
    best_rmse, best_perm = np.inf, tuple(range(len(lid)))
    for perm in itertools.permutations(range(len(lid))):
        _R, _t, rmse = svd_rigid(lid[list(perm)], cam)
        if rmse < best_rmse:
            best_rmse, best_perm = rmse, perm
    return lid[list(best_perm)], float(best_rmse)


def auto_detect_scene(bag, verbose=False, intrinsics_override=None, roi_override=None):
    from camera_detect import detect as cam_detect
    from lidar_detect import detect as lidar_detect
    from calibrate import sort_pattern_centers
    from validate import project_cam

    meta = dict(bag=bag, ok=False)
    if intrinsics_override and intrinsics_override.get("K"):
        K = np.asarray(intrinsics_override["K"], float).tolist()
        D = np.asarray(intrinsics_override.get("D", [0, 0, 0, 0, 0]), float).tolist()
        _, _, W, H, dmodel = extract_intrinsics(bag)
        meta.update(K_source="GUI")
    else:
        K, D, W, H, dmodel = extract_intrinsics(bag)
        meta.update(K_source="config/intrinsics.json (棋盘格标定)")
    meta.update(K=K, D=D, image_size=[W, H], distortion_model=dmodel)

    fs = sorted(x for x in glob.glob(f"{DATA_DIR}/{bag}_img_*.png")
                if "_aruco" not in x)
    if not fs:
        meta["reason"] = "no extracted image"
        return None, None, meta
    cr = cam_detect(fs[0], K=K, D=D, verbose=verbose)
    if not cr["ok"]:
        meta["reason"] = "camera: " + str(cr.get("reason"))
        return None, None, meta
    cam = sort_pattern_centers(cr["centers_cam"], "camera")

    cloud = f"{DATA_DIR}/{bag}_cloud.npy"
    roi, info = auto_roi(cloud, verbose=verbose)
    # 人工确认过的 ROI 不依赖 auto_roi 成功：自动平面拟合失败时仍可用手调框继续标定。
    if roi is None and roi_override is None:
        meta["reason"] = "lidar: " + str(info.get("reason"))
        return None, None, meta
    if roi_override is not None:
        # 人工在 GUI 确认过的 ROI：直接用，不再用硬编码 PEAK_TO_CENTER 偏移。
        # 但 plane_hint 仍重新拟合——从确认 ROI 内的高反点取平面，比旧 hint 更贴合。
        roi2 = tuple(float(x) for x in roi_override)
        a = np.load(cloud)
        p, it = a[:, :3], a[:, 3]
        xmin, xmax, ymin, ymax, zmin, zmax = roi2
        m = ((p[:, 0] >= xmin) & (p[:, 0] <= xmax) & (p[:, 1] >= ymin) &
             (p[:, 1] <= ymax) & (p[:, 2] >= zmin) & (p[:, 2] <= zmax) &
             (it > CFG.INTENSITY_TH))
        if roi is None:
            # 自动 ROI 失败（例如 bad normal）：用人工框本身构造平面提示，
            # 后续优先从框内高反点重新拟合，拟合不出来则用大致朝向 +x。
            ctr = np.array([(xmin + xmax) / 2, (ymin + ymax) / 2, (zmin + zmax) / 2])
            info = dict(center=ctr.round(3).tolist(), norm=[1.0, 0.0, 0.0],
                        peak=ctr.round(3).tolist(), n_inliers=int(m.sum()),
                        reason=str(info.get("reason", "auto_roi failed")),
                        roi_source="user-confirmed")
        pc, pn = (np.asarray(info["center"]), np.asarray(info["norm"]))
        if m.sum() > 200:
            try:
                cc, nn, _ = fit_plane_strict(p[m].astype(float))
                # 同 auto_roi：板面可能朝 +y/+z，按最大分量翻正，不能只认 +x。
                kk = int(np.argmax(np.abs(nn)))
                if nn[kk] < 0:
                    nn = -nn
                if np.max(np.abs(nn)) > 0.5:
                    pc, pn = cc, nn
            except Exception:
                pass
        hint = (np.asarray(pc), np.asarray(pn))
        meta["roi_source"] = "user-confirmed"
    else:
        peak = np.asarray(info["peak"])
        norm = np.asarray(info["norm"])
        # PEAK_TO_CENTER 是朝 +x 板面的经验偏移；板面朝其它轴时峰值本身就在板面上，
        # 直接用拟合出的板面中心，不要套 +x 偏移。
        center = peak + PEAK_TO_CENTER if abs(norm[0]) >= 0.5 else np.asarray(info["center"])
        roi2 = (float(center[0] - ROI_HALF_SIZE[0]), float(center[0] + ROI_HALF_SIZE[0]),
                float(center[1] - ROI_HALF_SIZE[1]), float(center[1] + ROI_HALF_SIZE[1]),
                float(center[2] - ROI_HALF_SIZE[2]), float(center[2] + ROI_HALF_SIZE[2]))
        hint = (np.asarray(info["center"]), np.asarray(info["norm"]))
        meta["roi_source"] = "auto"
    lr = lidar_detect(cloud, roi2, plane_hint=hint, verbose=verbose)
    if not lr["ok"]:
        meta["reason"] = "lidar: " + str(lr.get("reason"))
        return None, None, meta
    lid = sort_pattern_centers(lr["centers"], "lidar")
    # 板面朝 +y 时 sort_pattern_centers 的 lidar 分支会镜像 x 顺序，导致对应错配；
    # 用刚体 RMSE 自动挑正确对应（4 点，24 种排列，开销可忽略）。
    lid, match_rmse = match_centers(lid, cam)
    meta["match_rmse"] = float(match_rmse)  # 供检测器契约计算置信度
    if verbose:
        print(f"  圆心对应 RMSE={match_rmse * 1000:.2f} mm")

    # 相机圆心投影到像素（含畸变，与相机侧 projectPoints 一致）
    u, v = project_cam(cam, K, D)
    meta.update(ok=True, roi=roi2, plane_norm=info["norm"],
                plane_center=info["center"], n_lidar_inliers=info["n_inliers"],
                camera_px=np.column_stack([u, v]).tolist(),
                lidar_centers=lid.tolist(), camera_centers=cam.tolist())
    if verbose:
        print(f"  [{bag[-14:]}] OK  ROI={tuple(round(x,2) for x in roi2)} normal={info['norm']}")
    return cam, lid, meta


def auto_calibrate(bags, verbose=True, intrinsics_override=None, roi_db=None):
    """roi_db: {bag: (xmin,xmax,ymin,ymax,zmin,zmax)} 人工确认过的 ROI 覆盖。"""
    from calibrate import svd_rigid, T_from_Rt, factory_T
    found, last_K, last_D = [], None, None
    for bag in bags:
        if verbose:
            print(f"\n===== {bag} =====")
        roi_ov = (roi_db or {}).get(bag)
        cam, lid, meta = auto_detect_scene(bag, verbose=verbose,
                                           intrinsics_override=intrinsics_override,
                                           roi_override=roi_ov)
        if not meta["ok"]:
            if verbose:
                print(f"  SKIP: {meta.get('reason')}")
            continue
        last_K, last_D = meta["K"], meta["D"]
        # 4 个圆孔无 ID，矩形有 180° 对称歧义：单场景 RMSE 相近但外参可能完全相反。
        # 保留所有低残差对应，稍后按「多场景外参一致性」全局挑选。
        cands = []
        for perm in itertools.permutations(range(len(lid))):
            R, t, rmse = svd_rigid(lid[list(perm)], cam)
            if rmse < 0.02:
                cands.append(dict(rmse=rmse, lid=lid[list(perm)], T=T_from_Rt(R, t)))
        if not cands:
            continue
        cands.sort(key=lambda x: x["rmse"])
        found.append(dict(bag=bag, cam=cam, meta=meta, cands=cands))
        if verbose:
            print(f"  单场景最优 RMSE={cands[0]['rmse']*1000:.1f} mm，候选对应 {len(cands)} 种")

    if not found:
        raise RuntimeError("no scene detected (auto calibration failed)")

    def combo_cost(combo):
        Ts = [s["cands"][j]["T"] for s, j in zip(found, combo)]
        c = 0.0
        for i in range(len(Ts)):
            for j in range(i + 1, len(Ts)):
                c += np.linalg.norm(Ts[i][:3, 3] - Ts[j][:3, 3])
                c += 0.3 * np.linalg.norm(Ts[i][:3, :3] - Ts[j][:3, :3])
        return c

    best = min(itertools.product(*[range(len(s["cands"])) for s in found]),
               key=combo_cost)
    if verbose and len(found) > 1:
        print(f"  多场景一致性选择：代价 {combo_cost(best):.3f}（越小越一致）")

    Ls, Cs, scenes = [], [], []
    for s, j in zip(found, best):
        pick = s["cands"][j]
        bag, cam, meta = s["bag"], s["cam"], s["meta"]
        R, t, rmse = svd_rigid(pick["lid"], cam)
        scenes.append(dict(bag=bag, T=pick["T"].tolist(), rmse_m=rmse,
                           lidar=pick["lid"].tolist(), camera=cam.tolist(),
                           camera_px=meta["camera_px"], roi=meta["roi"],
                           roi_source=meta.get("roi_source", "auto"), auto=True))
        Ls.append(pick["lid"]); Cs.append(cam)
        if verbose:
            print(f"  {bag[-14:]}: 选用 RMSE={rmse*1000:.1f} mm，t={t.round(3).tolist()}")
    L, C = np.vstack(Ls), np.vstack(Cs)
    R, t, rmse = svd_rigid(L, C)
    T = T_from_Rt(R, t)
    K = last_K or CFG.K_BAG
    D = last_D or CFG.D_BAG
    result = dict(T_cam_lidar=T.tolist(), R=R.tolist(), P=t.tolist(),
                  rmse_m=rmse, n_pairs=len(L), K=K, D=D,
                  factory_T=factory_T().tolist(), scenes=scenes, auto=True)
    if verbose:
        print(f"\n===== AUTO MULTI-SCENE =====\n  RMSE={rmse*1000:.1f} mm (N={len(L)})")
        print(T)
    return result


if __name__ == "__main__":
    import json
    np.set_printoptions(suppress=True, precision=4)
    from config import BAGS
    result = auto_calibrate(BAGS, verbose=True)
    out = CALIB_AUTO_JSON
    json.dump(result, open(out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(f"\nSaved: {out}")
