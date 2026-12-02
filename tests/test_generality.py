"""通用化基础测试：靶标定义 / 统一检测契约 / 统一 Scene 模型。

这些测试保证新增抽象不改变现有 A/B 的任何行为。
"""
import json
import os

import numpy as np
import pytest

import config as CFG


# ---------------- 靶标定义 ----------------
def test_targets_defined_and_loaded():
    ts = CFG.list_targets()
    ids = {t["id"] for t in ts}
    assert {"circle_aruco", "chessboard"} <= ids
    t = CFG.load_target("circle_aruco")
    assert t["type"] == "circle_aruco"
    assert t["feature_type"] == "circle_center"
    assert len(t["layout"]["aruco_ids"]) == 4
    cb = CFG.load_target("chessboard")
    assert cb["type"] == "chessboard"
    assert cb["feature_type"] == "board_plane"


def test_target_geometry_matches_settings_baseline():
    """靶标默认几何 + settings 覆盖后，必须与用户当前实测值一致。"""
    g = CFG.geometry_dict()
    assert g["ARUCO_IDS"] == [1, 2, 4, 3]
    assert g["CIRCLE_RADIUS"] == pytest.approx(0.12)
    assert g["DELTA_HEIGHT_CIRC"] == pytest.approx(0.39)


def test_unknown_target_rejected():
    with pytest.raises(ValueError):
        CFG.load_target("no_such_target")


# ---------------- 检测契约 ----------------
def test_detector_registry_and_dispatch():
    import detectors as DET
    assert set(DET.registered_types()) >= {"circle_aruco", "chessboard"}
    d = DET.get_detector("circle_aruco")
    assert d.feature_type == "circle_center"
    with pytest.raises(KeyError):
        DET.get_detector("unknown")


def test_chessboard_detector_plane_and_failure():
    import detectors as DET
    th = np.linspace(0, 2 * np.pi, 100, endpoint=False)
    pts = np.column_stack([0.3 * np.cos(th), 0.3 * np.sin(th), np.zeros(100)])
    scene = dict(bag="syn", n_cam=[0, 0, 1], p_cam=[0, 0, 0.5],
                 n_lidar=None, lidar_points=pts.tolist(), err_px=0.2)
    d = DET.detect_scene(scene, "chessboard")
    assert d.ok and d.feature_type == "board_plane"
    assert np.allclose(d.features["n_lidar"], [0, 0, 1], atol=1e-6)
    bad = DET.detect_scene({"bag": "bad"}, "chessboard")
    assert not bad.ok and "缺少字段" in bad.reason


def test_circle_detector_equivalent_to_legacy(monkeypatch):
    """适配器必须把参数原样传给 auto_detect_scene，并逐点透传结果。

    CI 无真实 bag/抽取数据，故用桩函数验证适配契约（非检测算法本身）。
    """
    import detectors as DET
    import auto_config as AC

    cam = np.array([[-0.25, 0.195, 0.5], [0.25, 0.195, 0.5],
                    [0.25, -0.195, 0.5], [-0.25, -0.195, 0.5]])
    lid = cam + np.array([0.001, -0.002, 0.003])
    roi = [0, 1, 0, 1, 0, 1]
    calls = {}

    def fake_auto_detect(bag, **kw):
        calls["bag"] = bag
        calls["kw"] = kw
        return cam, lid, dict(ok=True, camera_centers=cam, lidar_centers=lid,
                              match_rmse=0.003, camera_px=[[1, 2]] * 4)

    monkeypatch.setattr(AC, "auto_detect_scene", fake_auto_detect)
    d = DET.detect_scene({"bag": "syn_bag", "roi": roi}, "circle_aruco")
    assert d.ok
    assert calls["bag"] == "syn_bag" and calls["kw"]["roi_override"] == roi
    assert np.allclose(d.features["camera_centers"], cam)
    assert np.allclose(d.features["lidar_centers"], lid)
    assert d.confidence == pytest.approx(0.7)  # 3mm → 1-0.003/0.010


def test_pipeline_detect_scenes():
    from calibration_pipeline import detect_scenes
    import detectors as DET
    th = np.linspace(0, 2 * np.pi, 60, endpoint=False)
    pts = np.column_stack([0.2 * np.cos(th), 0.2 * np.sin(th), np.zeros(60)])
    scenes = [dict(bag="syn", n_cam=[0, 0, 1], p_cam=[0, 0, 0.4],
                   n_lidar=[0, 0, 1], lidar_points=pts.tolist())]
    out = detect_scenes(scenes, "chessboard")
    assert len(out) == 1 and out[0][1].ok


# ---------------- Scene 模型 ----------------
def test_scene_roundtrip_all_calibration_scenes():
    """Scene 往返必须与 calibration.json 的 scene 结构逐字段一致。

    CI 无真实结果文件，用与真实结构同形的合成 scene（含圆心/外参/ROI）。
    """
    from scene_model import Scene
    scenes = [{
        "bag": "syn_bag", "auto": True,
        "T": np.eye(4).tolist(), "rmse_m": 0.0042,
        "camera": [[-0.25, 0.195, 0.5], [0.25, 0.195, 0.5],
                   [0.25, -0.195, 0.5], [-0.25, -0.195, 0.5]],
        "lidar": [[-0.249, 0.193, 0.503], [0.251, 0.193, 0.503],
                  [0.251, -0.197, 0.503], [-0.249, -0.197, 0.503]],
        "camera_px": [[100, 80], [200, 80], [200, 160], [100, 160]],
        "roi": [-1, 1, -1, 1, 0, 1], "roi_source": "manual",
    }]
    for s in scenes:
        out = Scene.from_result_dict(s).to_result_dict()
        for k, v in s.items():
            assert k in out
            assert out[k] == v


def test_scene_from_detection_and_quality_input():
    from scene_model import Scene
    import detectors as DET
    th = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    pts = np.column_stack([0.2 * np.cos(th), 0.2 * np.sin(th), np.zeros(40)])
    scene = dict(bag="syn", n_cam=[0, 0, 1], p_cam=[0, 0, 0.4],
                 n_lidar=[0, 0, 1], lidar_points=pts.tolist())
    d = DET.detect_scene(scene, "chessboard")
    sc = Scene.from_detection(scene, d)
    assert sc.feature_type == "board_plane"
    assert sc.to_quality_input() is None  # 平面场景没有圆心，质量视角覆盖不适用
    # 圆孔场景可产出质量诊断输入（合成，避免依赖未入库的标定结果）
    camera = [[-0.25, 0.195, 0.5], [0.25, 0.195, 0.5],
              [0.25, -0.195, 0.5], [-0.25, -0.195, 0.5]]
    r = {"bag": "syn_bag", "T": np.eye(4).tolist(), "rmse_m": 0.004,
         "camera": camera, "lidar": camera}
    circle = Scene.from_result_dict(r)
    q = circle.to_quality_input()
    assert q is not None and q["bag"] == r["bag"]
    assert np.allclose(q["camera"], r["camera"])
