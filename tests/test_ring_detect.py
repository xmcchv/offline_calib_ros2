"""方法 C 高反圆环检测的纯函数测试（合成数据）。

验证算法链路正确（Otsu 阈值 → 体素 → 聚类 → IRLS 圆拟合 → 矩形筛选），
不验证真实精度（需高反环板数据，当前无法覆盖）。
"""
import numpy as np
import pytest

from detectors.ring_detect import (
    high_intensity_threshold, voxel_max_intensity, fit_circle_irls,
    detect_ring_centers, _rectangle_err,
)
from detectors import detect_scene, registered_types


def _synthetic_ring_cloud(seed=42, n_per_ring=400, n_bg=3000):
    rng = np.random.default_rng(seed)
    dw, dh, r = 0.5, 0.39, 0.12
    true = np.array([[-dw/2, dh/2, 0], [dw/2, dh/2, 0],
                     [dw/2, -dh/2, 0], [-dw/2, -dh/2, 0]])
    pts, inten = [], []
    for c in true:
        th = rng.uniform(0, 2 * np.pi, n_per_ring)
        rr = r + rng.normal(0, 0.002, n_per_ring)
        pts.append(np.column_stack([c[0] + rr*np.cos(th), c[1] + rr*np.sin(th),
                                    np.zeros(n_per_ring)]))
        inten.append(rng.uniform(180, 220, n_per_ring))
    # 低强度背景板面，模拟真实场景里的大量非高反点
    pts.append(np.column_stack([rng.uniform(-0.8, 0.8, n_bg),
                                rng.uniform(-0.7, 0.7, n_bg), np.zeros(n_bg)]))
    inten.append(rng.uniform(90, 110, n_bg))
    return np.column_stack([np.vstack(pts), np.concatenate(inten)]), true


def test_high_intensity_threshold_otsu():
    it = np.concatenate([np.full(1000, 100.0), np.full(1000, 200.0)])
    th, info = high_intensity_threshold(it)
    assert th is not None
    assert 100 < th <= 200
    # 两离散 bin 时 Otsu 落在下界，最终阈值由相对高位 100+0.55*(200-100)=155 主导
    assert th == pytest.approx(155.0)
    assert info["otsu"] >= 100
    assert info["n_points"] == 2000


def test_high_intensity_threshold_failures():
    th, info = high_intensity_threshold(np.array([1.0, 2.0]))
    assert th is None and "不足" in info["reason"]
    th, info = high_intensity_threshold(np.full(100, 50.0))
    assert th is None and "无变化" in info["reason"]


def test_voxel_keeps_max_intensity():
    pts = np.array([[0.01, 0.01, 0], [0.02, 0.02, 0], [0.5, 0.5, 0]])
    it = np.array([10.0, 99.0, 5.0])
    vp, vi = voxel_max_intensity(pts, it, leaf=0.1)
    assert len(vp) == 2
    assert 99.0 in vi and 5.0 in vi and 10.0 not in vi


def test_fit_circle_irls_recovers_circle():
    rng = np.random.default_rng(1)
    th = np.linspace(0, 2*np.pi, 200, endpoint=False)
    xy = np.column_stack([0.3 + 0.12*np.cos(th), -0.2 + 0.12*np.sin(th)])
    xy += rng.normal(0, 0.002, xy.shape)
    fit = fit_circle_irls(xy)
    assert fit is not None
    cx, cy, r, rms = fit
    assert abs(cx - 0.3) < 0.005 and abs(cy + 0.2) < 0.005
    assert abs(r - 0.12) < 0.005 and rms < 0.005


def test_rectangle_err_full_distance():
    c = np.array([[-0.25, 0.195], [0.25, 0.195],
                  [0.25, -0.195], [-0.25, -0.195]])
    # 全距 0.5×0.39，误差应接近 0
    assert _rectangle_err(c, 0.5, 0.39) < 0.01
    assert _rectangle_err(c, 1.0, 1.0) > 0.5


def test_detect_ring_centers_synthetic():
    cloud, true = _synthetic_ring_cloud()
    res = detect_ring_centers(cloud, dw=0.5, dh=0.39, radius=0.12,
                              det_cfg=dict(voxel_leaf=0.02,
                                           min_cluster_points=20,
                                           cluster_tolerance=0.06))
    assert res["ok"], res.get("reason")
    assert res["centers"].shape == (4, 3)
    assert res["rect_err"] < 0.02
    errs = [np.min(np.linalg.norm(true - d, axis=1)) for d in res["centers"]]
    assert max(errs) < 0.005  # 5 mm


def test_bad_geometry_rejected():
    cloud, _ = _synthetic_ring_cloud()
    # 把几何要求改成完全不符的矩形，应被筛选拒绝
    res = detect_ring_centers(cloud, dw=2.0, dh=2.0, radius=0.12,
                              det_cfg=dict(voxel_leaf=0.02,
                                           min_cluster_points=20,
                                           cluster_tolerance=0.06))
    assert not res["ok"]
    assert "几何" in res["reason"]


def test_high_reflect_ring_registered():
    assert "high_reflect_ring" in registered_types()
    t = {"id": "high_reflect_ring", "type": "high_reflect_ring",
         "feature_type": "circle_center", "geometry": {}, "detection": {}}
    cloud, _ = _synthetic_ring_cloud()
    # 相机侧需要真实图像，合成场景只测雷达侧调用链；缺图像应给出明确原因
    d = detect_scene({"bag": "nonexistent", "cloud": cloud}, t)
    assert not d.ok
    assert "图像" in d.reason
