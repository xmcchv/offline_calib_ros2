# -*- coding: utf-8 -*-
"""棋盘格「平面约束」相机-雷达外参标定（借鉴 Autoware Calibration Toolkit）。

与现有 FAST-Calib 圆孔法的本质区别：
  - 圆孔法：相机侧 ArUco+圆孔圆心、雷达侧 RANSAC 圆心 → 4 对圆心「点对点」SVD；
  - 本方法：相机侧棋盘格角点 solvePnP 给出 board 平面位姿、雷达侧人工点选板面点
    PCA 拟合出平面法向 → 多视角「平面对平面」配准，不做点对点对应。

为什么这样：雷达在棋盘格黑白交界上打不出稳定"角点"，但能稳定打出一整片板面。
所以绕开点对应，让所有雷达板面点在变换后落到相机侧 board 平面上。

坐标约定（与项目其余部分一致）：
  p_cam = R · p_lidar + t，即 T_cam_lidar = [R t; 0 1]，求的是雷达→相机。

算法（对应 Autoware calibrationtoolkit.cpp:calibrateSensor）：
  1) 旋转初值：多视角法向对 (n_lidar_i, n_cam_i) 的 Kabsch/Wahba 解（SVD 正交 Procrustes）；
  2) 平移初值：给定 R，t = mean_i (p_cam_i - R · centroid(雷达板面点_i))；
  3) 联合优化：scipy least_squares 最小化所有板面点到对应 board 平面的距离
     + 法向夹角残差（Autoware 用 nlopt COBYLA，这里用现成 scipy，避免引入新依赖）。

单个视角的数据 dict 约定：
  dict(bag=..., n_cam=[3], p_cam=[3], n_lidar=[3] or None,
       lidar_points=(M,3) 或 list, err_px=float, source=...)
当 n_lidar 为 None 时，从 lidar_points 用 PCA 重新拟合。
"""
import json
import os

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

import config as CFG


# ---------------------------------------------------------------- 平面拟合
def fit_plane(pts, min_points=6):
    """PCA/SVD 平面拟合：返回 (center[3], normal[3], rms_m, n_points)。

    normal 方向不唯一（± 等价），由调用方按需要翻正。
    """
    p = np.asarray(pts, float).reshape(-1, 3)
    if len(p) < min_points:
        raise ValueError(f"板面点不足: {len(p)} < {min_points}")
    c = p.mean(axis=0)
    q = p - c
    _, s, vt = np.linalg.svd(q, full_matrices=False)
    n = vt[-1]
    dist = q @ n
    rms = float(np.sqrt(np.mean(dist ** 2)))
    return c, n, rms, len(p)


def orient_normal_towards(n, origin):
    """把法向翻正为「朝向 origin」（雷达系里 origin 通常是传感器原点 [0,0,0]）。

    这样 n_lidar 与 n_cam（solvePnP 的 board 法向，通常朝向相机）符号约定一致，
    Kabsch 初值不会被 ± 歧义带偏。
    """
    n = np.asarray(n, float).ravel()
    o = np.asarray(origin, float).ravel()
    if np.dot(n, -o) < 0:
        n = -n
    return n / np.linalg.norm(n)


def normalize_scene(sc):
    """补齐单个视角：n_lidar 缺失则从点集 PCA，点集为空则报错。"""
    out = dict(sc)
    pts = np.asarray(sc.get("lidar_points"), float).reshape(-1, 3)
    if len(pts) < 6:
        raise ValueError(f"{sc.get('bag', '?')} 板面点不足 ({len(pts)})")
    c, n, rms, np_ = fit_plane(pts)
    n_lidar = sc.get("n_lidar")
    if n_lidar is None:
        n_lidar = orient_normal_towards(n, np.zeros(3))
    else:
        n_lidar = np.asarray(n_lidar, float).ravel()
        n_lidar = n_lidar / np.linalg.norm(n_lidar)
    dists = np.abs((pts - c) @ n)
    keep = dists <= max(0.05, 3 * rms)   # 剔除离群点后重拟合，稳健
    if keep.sum() >= 6:
        c, n, rms, np_ = fit_plane(pts[keep])
        n_lidar = orient_normal_towards(n, np.zeros(3))
        pts = pts[keep]
    out.update(lidar_points=pts, n_lidar=n_lidar, plane_center=c,
               plane_rms=rms, n_used=int(len(pts)))
    return out


# ---------------------------------------------------------------- 初值
def _kabsch_rotation(src, dst):
    """Kabsch：求 R 使 R·src_i ≈ dst_i（行向量）。带 det 修正。"""
    a = np.asarray(src, float)
    b = np.asarray(dst, float)
    ca, cb = a.mean(0), b.mean(0)
    h = (a - ca).T @ (b - cb)
    u, _, vt = np.linalg.svd(h)
    r = vt.T @ u.T
    if np.linalg.det(r) < 0:
        vt[-1] *= -1
        r = vt.T @ u.T
    return r


def initial_guess(scenes):
    """旋转用多视角法向 Kabsch，平移用质心差平均。"""
    nl = np.array([s["n_lidar"] for s in scenes], float)
    nc = np.array([s["n_cam"] for s in scenes], float)
    # 法向配对翻正：以第一个视角为基准，逐个消除 ± 歧义
    n0 = np.array([np.sign(np.dot(nl[i], nc[i])) or 1.0 for i in range(len(scenes))])
    r = _kabsch_rotation(nl * n0[:, None], nc)
    t_list = []
    for s in scenes:
        centroid = np.asarray(s["lidar_points"], float).mean(axis=0)
        p_cam = np.asarray(s["p_cam"], float).ravel()
        t_list.append(p_cam - r @ centroid)
    t = np.mean(t_list, axis=0)
    return r, t


# ---------------------------------------------------------------- 残差与优化
def _residuals(x, scenes, normal_weight=0.05):
    r = Rotation.from_rotvec(x[:3]).as_matrix()
    t = x[3:6]
    res = []
    for s in scenes:
        q = np.asarray(s["lidar_points"], float)
        n_c = np.asarray(s["n_cam"], float).ravel()
        p_c = np.asarray(s["p_cam"], float).ravel()
        n_l = np.asarray(s["n_lidar"], float).ravel()
        # 点到平面距离（相机系）：(R q + t - p_cam) · n_cam
        pc = (r @ q.T).T + t
        d = (pc - p_c) @ n_c
        res.append(d)
        # 法向残差：R·n_lidar 与 n_cam 的夹角（带符号稳定化）
        rn = r @ n_l - n_c * np.sign(np.dot(r @ n_l, n_c))
        res.append(rn * normal_weight)
    return np.concatenate(res)


def solve_extrinsic(scenes, normal_weight=0.05, max_nfev=400, verbose=False):
    """多视角平面配准，求 T_cam_lidar。

    scenes: list[dict]，见模块说明。至少 3 个视角且法向有差异，否则旋转绕法向不可观。
    返回 dict(ok, T, R, t, rmse_m, per_scene, degeneracy)。
    """
    scenes = [normalize_scene(s) for s in scenes]
    n_sc = len(scenes)
    if n_sc < 3:
        return dict(ok=False, reason=f"视角不足: {n_sc} < 3（至少 3 个不同朝向）")

    # 退化检测：相机系法向张成的秩必须 >= 2（都平行则绕法向旋转不可观）
    nc = np.array([s["n_cam"] for s in scenes], float)
    rank = int(np.linalg.matrix_rank(nc - nc.mean(0), tol=1e-3))
    degeneracy = ""
    if rank < 2:
        degeneracy = ("警告：所有视角棋盘格朝向几乎一致（法向秩=%d），绕板面法向的旋转不可观；"
                      "请重录至少 3 个板面朝向不同的场景。" % rank)

    r0, t0 = initial_guess(scenes)
    x0 = np.concatenate([Rotation.from_matrix(r0).as_rotvec(), t0])
    sol = least_squares(_residuals, x0, args=(scenes, normal_weight), max_nfev=max_nfev)
    r = Rotation.from_rotvec(sol.x[:3]).as_matrix()
    t = sol.x[3:6]

    T = np.eye(4)
    T[:3, :3] = r
    T[:3, 3] = t
    # 逐场景统计（点到平面 RMS + 法向夹角）
    per = []
    all_d = []
    for s in scenes:
        q = np.asarray(s["lidar_points"], float)
        n_c = np.asarray(s["n_cam"], float).ravel()
        p_c = np.asarray(s["p_cam"], float).ravel()
        n_l = np.asarray(s["n_lidar"], float).ravel()
        pc = (r @ q.T).T + t
        d = (pc - p_c) @ n_c
        all_d.append(d)
        rn = r @ n_l
        ang = np.degrees(np.arccos(np.clip(abs(np.dot(rn, n_c)), 0, 1)))
        per.append(dict(bag=s.get("bag", ""), image=s.get("image", ""),
                        rms_m=float(np.sqrt(np.mean(d ** 2))),
                        normal_deg=float(ang), n_used=int(len(q)),
                        plane_rms_m=float(s.get("plane_rms", 0.0)),
                        err_px=float(s.get("err_px", 0.0))))
    rmse = float(np.sqrt(np.mean(np.concatenate(all_d) ** 2)))
    out = dict(ok=True, T=T.tolist(), R=r.tolist(), t=t.tolist(),
               rmse_m=rmse, n_scenes=n_sc, per_scene=per,
               degeneracy=degeneracy, cost=float(sol.cost),
               method="chessboard-plane (Kabsch init + least_squares)",
               convention="p_cam = R @ p_lidar + t")
    if verbose:
        print(f"棋盘格平面配准: {n_sc} 视角, 点到平面 RMS={rmse*1000:.2f} mm")
        for s in per:
            print(f"  {s['bag']} {s['image']}: {s['rms_m']*1000:.2f} mm, "
                  f"法向 {s['normal_deg']:.2f}°, {s['n_used']} 点")
        if degeneracy:
            print("  " + degeneracy)
    return out


# ---------------------------------------------------------------- 结果落盘
def save_result(result, path=None):
    """写 config/calibration_chessboard.json（与圆孔法结果隔离）。"""
    path = path or os.path.join(CFG.CONFIG_DIR, "calibration_chessboard.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    return path


def load_result():
    p = os.path.join(CFG.CONFIG_DIR, "calibration_chessboard.json")
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="棋盘格平面约束外参标定")
    ap.add_argument("--scenes", required=True, help="视角 JSON 文件（list[dict]）")
    ap.add_argument("--save", action="store_true", help="保存到 config/calibration_chessboard.json")
    a = ap.parse_args()
    data = json.load(open(a.scenes, encoding="utf-8"))
    res = solve_extrinsic(data, verbose=True)
    print("T_cam_lidar =\n", np.asarray(res["T"]) if res["ok"] else res["reason"])
    if a.save and res["ok"]:
        print("saved:", save_result(res))
