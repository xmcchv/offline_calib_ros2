"""外参求解：相机/雷达圆心对应 -> SVD 刚体变换，单场景 + 多场景联合。

约定：p_cam = T_cam_lidar · p_lidar
用法：
    python calibrate.py
输出：output/calibration.json 与控制台打印
"""
import glob
import json
import os

import numpy as np

from config import (DATA_DIR, OUT_DIR, CALIB_JSON, BAGS, ROI_DB, K_BAG, D_BAG,
                    K_USER, D_USER)
from camera_detect import detect as cam_detect
from lidar_detect import detect as lidar_detect

np.set_printoptions(suppress=True, precision=4)


def cross2(a, b):
    return a[0] * b[1] - a[1] * b[0]


def sort_pattern_centers(pts, axis_mode):
    """移植上游 sortPatternCenters，保证相机/雷达圆心顺序一致。"""
    pts = np.asarray(pts, float).copy()
    if axis_mode == "lidar":
        work = np.column_stack([-pts[:, 1], -pts[:, 2], pts[:, 0]])
    else:
        work = pts.copy()
    c = work.mean(0)
    ang = np.arctan2(work[:, 1] - c[1], work[:, 0] - c[0])
    v = work[np.argsort(ang)]
    if cross2(v[1, :2] - v[0, :2], v[2, :2] - v[1, :2]) > 0:
        v[[1, 3]] = v[[3, 1]]
    if axis_mode == "lidar":
        return np.column_stack([v[:, 2], -v[:, 0], -v[:, 1]])
    return v


def svd_rigid(A, B):
    """最小二乘刚体变换，把 A（雷达）对齐到 B（相机）。"""
    ca, cb = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1
        R = Vt.T @ U.T
    t = cb - R @ ca
    rmse = np.sqrt(np.mean(np.sum((A @ R.T + t - B) ** 2, axis=1)))
    return R, t, rmse


def T_from_Rt(R, t):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


def factory_T():
    """bag 中 TF 树给出的出厂外参，仅作对照。"""
    def q2R(q):
        x, y, z, w = q
        return np.array([[1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w)],
                         [2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w)],
                         [2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)]])
    def Tt(t, q):
        M = np.eye(4)
        M[:3, :3], M[:3, 3] = q2R(q), t
        return M
    Tb_camlink = Tt([0.4, 0.0, 0.03], (-0.005, 0.068, 0.0, 0.998)) @ \
                 Tt([-0.0004, 0.0147, -0.0001], (0.009, -0.003, -0.002, 1.0))
    Topt = np.eye(4)
    Topt[:3, :3] = q2R((-0.5, 0.5, -0.5, 0.5))
    Tb_lidar = Tt([0.2662, 0.0, 0.0735], (-0.008, 0.001, 0.0, 1.0))
    return np.linalg.inv(Tb_camlink @ Topt) @ Tb_lidar


def image_for(bag):
    fs = sorted(f for f in glob.glob(f"{DATA_DIR}/{bag}_img_*.png")
                if "_aruco" not in f)
    return fs[0] if fs else None


def run(use_user_intrinsics=False, verbose=True):
    K, D = (K_USER, D_USER) if use_user_intrinsics else (K_BAG, D_BAG)
    Tfac = factory_T()
    scenes, Ls, Cs = [], [], []

    for bag in BAGS:
        if verbose:
            print(f"\n========== {bag} ==========")
        imgf = image_for(bag)
        cr = cam_detect(imgf, K=K, D=D, verbose=False)
        if not cr["ok"]:
            if verbose:
                print("  camera FAILED:", cr.get("reason"))
            continue
        cam = sort_pattern_centers(cr["centers_cam"], "camera")
        lr = lidar_detect(f"{DATA_DIR}/{bag}_cloud.npy", ROI_DB[bag], verbose=verbose)
        if not lr["ok"]:
            if verbose:
                print("  lidar FAILED:", lr.get("reason"))
            continue
        lid = sort_pattern_centers(lr["centers"], "lidar")
        # 按与 cam 相同的排序，把相机系圆心投影到像素（畸变为 0）
        u = K[0][0] * cam[:, 0] / cam[:, 2] + K[0][2]
        v = K[1][1] * cam[:, 1] / cam[:, 2] + K[1][2]
        cam_px_sorted = np.column_stack([u, v])
        R, t, rmse = svd_rigid(lid, cam)
        T = T_from_Rt(R, t)
        if verbose:
            print(f"  RMSE={rmse * 1000:.1f} mm  |dR|={np.linalg.norm(R - Tfac[:3,:3]):.3f} "
                  f"|dt|={np.linalg.norm(t - Tfac[:3,3]):.3f} m")
            print(T)
        scenes.append(dict(bag=bag, T=T.tolist(), rmse_m=rmse,
                           lidar=lid.tolist(), camera=cam.tolist(),
                           camera_px=cam_px_sorted.tolist(),
                           roi=ROI_DB[bag]))
        Ls.append(lid)
        Cs.append(cam)

    if len(scenes) == 0:
        raise RuntimeError("no scene calibrated")

    L, C = np.vstack(Ls), np.vstack(Cs)
    R, t, rmse = svd_rigid(L, C)
    T = T_from_Rt(R, t)
    result = dict(T_cam_lidar=T.tolist(), R=R.tolist(), P=t.tolist(),
                  rmse_m=rmse, n_pairs=len(L), K=K, D=D,
                  factory_T=Tfac.tolist(), scenes=scenes)

    if verbose:
        print("\n========== MULTI-SCENE ==========")
        print(f"  RMSE={rmse * 1000:.1f} mm (N={len(L)})")
        print(T)
        print("  Rcl =", R.tolist())
        print("  Pcl =", t.tolist())

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(CALIB_JSON, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"\nSaved: {CALIB_JSON}")
    return result


if __name__ == "__main__":
    run()
