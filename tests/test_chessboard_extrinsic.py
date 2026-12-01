"""棋盘格平面外参求解的合成数据单元测试（已知真值，加噪声检验精度）。"""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import chessboard_extrinsic as CE


R_TRUE = Rotation.from_euler("xyz", [12, -25, 8], degrees=True).as_matrix()
T_TRUE = np.array([0.35, -0.12, 0.60])


def make_scenes(n=3, noise_m=0.002, seed=42, distinct_normals=True):
    """生成 n 个视角的板面点云 + 相机侧法向/原点，整体满足 p_cam = R p_lidar + t。"""
    rng = np.random.default_rng(seed)
    normals = [(0.2, 0.5, 0.84), (-0.5, 0.3, 0.81), (0.6, -0.4, 0.69)]
    if not distinct_normals:
        normals = [(0.0, 0.7, 0.714)] * n
    scenes = []
    for k in range(n):
        n_l = np.array(normals[k % len(normals)], float)
        n_l /= np.linalg.norm(n_l)
        n_c = R_TRUE @ n_l
        c_l = n_l * (2.0 + 0.5 * k) + np.array([0.1 * k, 0.0, 0.0])
        u = np.cross(n_l, [0, 0, 1.0])
        u /= np.linalg.norm(u)
        v = np.cross(n_l, u)
        ij = np.array([[(i - 2) * 0.08, (j - 2) * 0.08]
                       for i in range(5) for j in range(5)])
        pts = (c_l + ij[:, 0:1] * u + ij[:, 1:2] * v
               + rng.normal(0, noise_m, size=(25, 3)))
        scenes.append(dict(bag=f"syn{k}", n_cam=n_c,
                           p_cam=R_TRUE @ c_l + T_TRUE,
                           lidar_points=pts))
    return scenes


def rotation_error_deg(R_est, R_ref):
    R_est, R_ref = np.asarray(R_est, float), np.asarray(R_ref, float)
    cos = (np.trace(R_est.T @ R_ref) - 1) / 2.0
    return float(np.degrees(np.arccos(np.clip(cos, -1, 1))))


def test_solve_extrinsic_recovers_known_transform():
    """2mm 噪声、3 视角：旋转误差应 <0.5°、平移 <10mm、点到面 RMS <5mm。"""
    r = CE.solve_extrinsic(make_scenes())
    assert r["ok"]
    assert rotation_error_deg(r["R"], R_TRUE) < 0.5
    assert np.linalg.norm(np.asarray(r["t"]) - T_TRUE) < 0.01
    assert r["rmse_m"] < 0.005
    assert len(r["per_scene"]) == 3


def test_solve_extrinsic_rejects_too_few_scenes():
    r = CE.solve_extrinsic(make_scenes(n=2))
    assert not r["ok"]
    assert "视角不足" in r["reason"]


def test_solve_extrinsic_warns_degenerate_normals():
    """所有视角法向一致时旋转绕法向不可观，应给出退化警告。"""
    r = CE.solve_extrinsic(make_scenes(n=4, distinct_normals=False))
    assert r["ok"]
    assert r.get("degeneracy")


def test_fit_plane_and_orientation():
    """平面拟合法向应可翻正朝向传感器原点，RMS 反映噪声量级。"""
    rng = np.random.default_rng(1)
    pts = np.column_stack([rng.normal(0, 0.1, 50),
                           rng.normal(0, 0.1, 50),
                           np.full(50, 2.0) + rng.normal(0, 0.002, 50)])
    c, n, rms, num = CE.fit_plane(pts)
    assert num == 50
    assert abs(c[2] - 2.0) < 0.01
    assert abs(abs(n[2]) - 1.0) < 0.01
    assert rms < 0.005
    oriented = CE.orient_normal_towards(n, np.zeros(3))
    assert oriented @ np.array([0.0, 0.0, -1.0]) > 0.99
