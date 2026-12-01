"""相机侧几何与 ArUco ID 顺序自动识别的单元测试（纯合成数据，无需 bag/图像）。"""
import numpy as np
import pytest
import cv2

import camera_detect as CD


K = np.array([[600.0, 0.0, 320.0],
              [0.0, 600.0, 240.0],
              [0.0, 0.0, 1.0]])
D = np.zeros(5)
MARKER = 0.16
DW_QR, DH_QR = 0.55, 0.35


def project_corners(order, rvec, tvec, noise_px=0.0, rng=None):
    """按给定 ID 顺序，把 board_geometry 的角点投影成合成观测角点。

    返回 {id: (4,2)像素角点}，模拟 ArUco 检测结果（ID 与板槽位的真实映射）。
    """
    board_corners, _ = CD.board_geometry(MARKER, DW_QR, DH_QR)
    det = {}
    for slot, bid in enumerate(order):
        obj = board_corners[slot].astype(np.float64)
        px, _ = cv2.projectPoints(obj, rvec, tvec, K, D)
        pts = px.reshape(4, 2)
        if noise_px and rng is not None:
            pts = pts + rng.normal(0, noise_px, size=pts.shape)
        det[int(bid)] = pts
    return det


def test_board_geometry_slot_layout():
    """4 个槽位应为左上/右上/右下/左下（顺时针），marker 与圆孔同序同象限。"""
    corners, circles = CD.board_geometry(MARKER, DW_QR, DH_QR)
    assert corners.shape == (4, 4, 3)
    assert circles.shape == (4, 3)
    # 槽位中心（取 4 角均值）的符号：i=0(-,+), i=1(+,+), i=2(+,-), i=3(-,-)
    centers = corners.mean(axis=1)
    expect = [(-1, 1), (1, 1), (1, -1), (-1, -1)]
    for i, (sx, sy) in enumerate(expect):
        assert np.sign(centers[i, 0]) == sx
        assert np.sign(centers[i, 1]) == sy
    # 圆孔中心符号与对应槽位一致
    for i, (sx, sy) in enumerate(expect):
        assert np.sign(circles[i, 0]) == sx
        assert np.sign(circles[i, 1]) == sy


def test_rank_id_orders_finds_correct_order_exact():
    """无噪声合成角点：应唯一找回真实 ID 顺序，RMS≈0，区分度极大。"""
    true_order = [1, 2, 4, 3]
    det = project_corners(true_order, np.array([0.1, -0.12, 0.05]),
                          np.array([0.0, 0.0, 1.6]))
    r = CD.rank_id_orders([det], K, D, MARKER, DW_QR, DH_QR)
    assert r["ok"]
    assert r["order"] == true_order
    assert r["rms"] < 0.01
    assert r["second_rms"] > 10 * max(r["rms"], 1e-9)
    assert r["confident"]


def test_rank_id_orders_different_slot_mapping():
    """换一组 ID→槽位映射（非默认 1,2,4,3）也应被正确识别。"""
    true_order = [7, 11, 3, 9]
    rng = np.random.default_rng(0)
    dets = []
    for rvec, tvec in [(np.array([0.05, 0.08, 0.0]), np.array([0.1, 0.0, 1.8])),
                       (np.array([-0.06, 0.03, 0.02]), np.array([-0.1, 0.05, 2.0]))]:
        dets.append(project_corners(true_order, rvec, tvec,
                                    noise_px=0.15, rng=rng))
    r = CD.rank_id_orders(dets, K, D, MARKER, DW_QR, DH_QR)
    assert r["ok"]
    assert r["order"] == true_order
    assert r["rms"] < 1.0
    assert r["confident"]
    assert r["n_images"] == 2


def test_rank_id_orders_noise_robust():
    """0.3px 角点噪声下仍能找回正确顺序。"""
    true_order = [1, 2, 4, 3]
    rng = np.random.default_rng(7)
    det = project_corners(true_order, np.array([0.0, 0.0, 0.0]),
                          np.array([0.0, 0.0, 1.5]), noise_px=0.3, rng=rng)
    r = CD.rank_id_orders([det], K, D, MARKER, DW_QR, DH_QR)
    assert r["ok"] and r["order"] == true_order
    assert r["rms"] < 1.0


def test_rank_id_orders_insufficient_detections():
    """不足 4 个 marker 时应明确失败，不返回伪造顺序。"""
    board_corners, _ = CD.board_geometry(MARKER, DW_QR, DH_QR)
    det = {1: np.zeros((4, 2)), 2: np.zeros((4, 2))}
    r = CD.rank_id_orders([det], K, D, MARKER, DW_QR, DH_QR)
    assert not r["ok"]
    assert "order" not in r
