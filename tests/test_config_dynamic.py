"""配置动态生效测试：修复 `from config import X` 把值固化进函数默认参数的问题。

GUI 运行时会修改 CFG 里的 K/D、板尺寸、ROI 等。若下游模块在 import 时用
`from config import X` 拿到副本，或把 X 写成函数默认参数，GUI 改完配置后
这些函数仍用旧值。本文件确保配置始终从 CFG 动态读取。
"""
import numpy as np
import pytest

import config as CFG
import camera_detect as CD
import lidar_detect as LD
import auto_config as AC


def test_board_geometry_follows_runtime_config(monkeypatch):
    """未显式传尺寸时，board_geometry 必须用 CFG 的当前值。"""
    monkeypatch.setattr(CFG, "MARKER_SIZE", 0.20)
    monkeypatch.setattr(CFG, "DELTA_WIDTH_QR", 0.60)

    corners, circles = CD.board_geometry()
    side = float(np.linalg.norm(corners[0, 1] - corners[0, 0]))
    assert side == pytest.approx(0.20, abs=1e-6)
    centers = corners.mean(axis=1)
    assert centers[1, 0] - centers[0, 0] == pytest.approx(1.20, abs=1e-6)

    # 显式传参仍优先于配置
    corners2, _ = CD.board_geometry(marker_size=0.10)
    side2 = float(np.linalg.norm(corners2[0, 1] - corners2[0, 0]))
    assert side2 == pytest.approx(0.10, abs=1e-6)


def test_lidar_ransac_follows_runtime_radius(monkeypatch):
    """ransac_circles 未显式传半径时，必须用 CFG.CIRCLE_RADIUS。"""
    r = 0.05
    th = np.linspace(0, 2 * np.pi, 120, endpoint=False)
    pts = np.column_stack([r * np.cos(th), r * np.sin(th), np.zeros_like(th)])

    monkeypatch.setattr(CFG, "CIRCLE_RADIUS", r)
    circles = LD.ransac_circles(pts, r_tol=0.003, n_iter=3000)
    assert len(circles) >= 1
    assert abs(circles[0, 2] - r) < 0.003

    # 配置半径改成明显不同的值后应检测不到（证明不是用了 import 时的旧默认值）
    monkeypatch.setattr(CFG, "CIRCLE_RADIUS", 0.12)
    circles2 = LD.ransac_circles(pts, r_tol=0.003, n_iter=3000)
    assert len(circles2) == 0


def test_board_geometry_from_config_follows_runtime(monkeypatch):
    """auto_config 的几何快照每次调用都重新读 CFG。"""
    monkeypatch.setattr(CFG, "MARKER_SIZE", 0.21)
    monkeypatch.setattr(CFG, "ARUCO_IDS", [9, 8, 7, 6])
    g = AC.board_geometry_from_config()
    assert g["marker_size"] == pytest.approx(0.21)
    assert g["aruco_ids"] == [9, 8, 7, 6]


def test_apply_config_updates_all_consumers():
    """gui.state._apply_config 后，所有下游模块读到同一份配置，无需反射同步。"""
    from gui.state import _apply_config

    before = CFG.geometry_dict()
    old_k = CFG.K_BAG
    try:
        _apply_config({
            "K_BAG": [[700.0, 0.0, 310.0], [0.0, 700.0, 230.0], [0.0, 0.0, 1.0]],
            "geometry": {"MARKER_SIZE": 0.22, "DELTA_WIDTH_CIRC": 0.44},
        })
        assert CFG.K_BAG[0][0] == pytest.approx(700.0)
        assert CD._resolve("K_BAG", None)[0][0] == pytest.approx(700.0)
        assert AC.board_geometry_from_config()["marker_size"] == pytest.approx(0.22)
        corners, circles = CD.board_geometry()
        side = float(np.linalg.norm(corners[0, 1] - corners[0, 0]))
        assert side == pytest.approx(0.22, abs=1e-6)
        assert abs(circles[1, 0] - circles[0, 0]) == pytest.approx(0.44, abs=1e-6)
    finally:
        CFG.apply_geometry(before, persist=False)
        CFG.K_BAG = old_k
