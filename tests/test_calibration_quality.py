"""标定质量诊断的合成数据测试：视角退化、系统偏差、不确定度量级。"""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import calibration_quality as CQ


R_TRUE = Rotation.from_euler("xyz", [12, -25, 8], degrees=True).as_matrix()
T_TRUE = np.array([0.35, -0.12, 0.60])


def make_result(normals, noise=0.001, bias=None, seed=11):
    """构造若干视角的标定结果；normals 为雷达系板面法向列表。"""
    rng = np.random.default_rng(seed)
    scenes = []
    for k, n_raw in enumerate(normals):
        n = np.asarray(n_raw, float)
        n /= np.linalg.norm(n)
        u = np.cross(n, [0, 0, 1.0])
        u /= np.linalg.norm(u)
        v = np.cross(n, u)
        center = n * (2.0 + 0.3 * k)
        ij = np.array([[-0.25, -0.195], [0.25, -0.195],
                       [0.25, 0.195], [-0.25, 0.195]])
        clean = center + ij[:, 0:1] * u + ij[:, 1:2] * v
        # 雷达点与相机点各自独立加噪，残差才有随机分布（否则恒为零，
        # 系统偏差检测的 bias_ratio 分母会退化）
        pts = clean + rng.normal(0, noise, size=clean.shape)
        cam = clean @ R_TRUE.T + T_TRUE + rng.normal(0, noise, size=clean.shape)
        if bias is not None:
            cam = cam + np.asarray(bias, float)
        scenes.append(dict(bag=f"syn{k}", lidar=pts.tolist(), camera=cam.tolist(),
                           rmse_m=noise))
    T = np.eye(4)
    T[:3, :3] = R_TRUE
    T[:3, 3] = T_TRUE
    return dict(T_cam_lidar=T.tolist(), rmse_m=noise, n_pairs=4 * len(scenes),
                scenes=scenes)


GOOD_NORMALS = [(0.2, 0.5, 0.84), (-0.5, 0.3, 0.81),
                (0.6, -0.4, 0.69), (-0.3, -0.6, 0.74)]


def test_diagnose_good_result():
    r = make_result(GOOD_NORMALS)
    d = CQ.diagnose(r, n_boot=120)
    assert d["ok"]
    assert d["verdict"] == "good"
    assert d["n_scenes"] == 4
    assert d["view_coverage"]["min_angle_deg"] > 10
    assert not d["view_coverage"]["degenerate"]
    assert not d["residuals"]["systematic_bias"]
    assert d["uncertainty"]["position_sigma_m"] < 0.005
    assert d["uncertainty"]["rotation_sigma_deg"] < 0.5


def test_diagnose_degenerate_views():
    """法向几乎相同的多视角应判为退化，即使 RMSE 很小。"""
    r = make_result([(0.010, 0.000, 1.0), (0.012, 0.001, 1.0),
                     (0.009, 0.003, 1.0)])
    d = CQ.diagnose(r, n_boot=60)
    assert d["view_coverage"]["degenerate"]
    assert d["view_coverage"]["min_angle_deg"] < 10
    assert d["verdict"] == "poor"
    assert any("退化" in s for s in d["issues"])


def test_diagnose_systematic_bias():
    """所有相机圆心加固定偏移，残差均值应显著非零。"""
    r = make_result(GOOD_NORMALS, noise=0.0005, bias=(0.004, -0.003, 0.006))
    d = CQ.diagnose(r, n_boot=60)
    assert d["residuals"]["systematic_bias"]
    assert d["verdict"] == "poor"
    assert any("系统偏差" in s for s in d["issues"])


def test_diagnose_insufficient_scenes():
    d = CQ.diagnose(dict(scenes=[{}], T_cam_lidar=np.eye(4).tolist()))
    assert not d["ok"]
    assert "至少需要 2" in d["reason"]


def test_summarize_contains_key_numbers():
    d = CQ.diagnose(make_result(GOOD_NORMALS), n_boot=60)
    s = CQ.summarize(d)
    assert "质量 good" in s
    assert "σ_t=" in s and "σ_R=" in s
