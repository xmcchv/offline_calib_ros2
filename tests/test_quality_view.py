# -*- coding: utf-8 -*-
"""质量诊断 tab：位姿 API 与内嵌三维页面的契约测试。"""
import json

import numpy as np
import pytest

import config as CFG
from calib_gui import app


def _scene(bag, normal, distance=2.0):
    """构造一块板的 4 个圆心（相机系），法向由 normal 给出。"""
    n = np.asarray(normal, float)
    n /= np.linalg.norm(n)
    x = np.cross([0, 1, 0], n)
    x /= np.linalg.norm(x)
    y = np.cross(n, x)
    c = np.array([0.0, 0.0, distance])
    pts = [c - 0.25 * x - 0.25 * y, c + 0.25 * x - 0.25 * y,
           c + 0.25 * x + 0.25 * y, c - 0.25 * x + 0.25 * y]
    return dict(bag=bag, camera=[p.tolist() for p in pts],
                lidar=[p.tolist() for p in pts], rmse_m=0.004)


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(CFG, "CALIB_JSON", str(tmp_path / "calibration.json"))
    monkeypatch.setattr(CFG, "QUALITY_JSON", str(tmp_path / "quality_report.json"))
    return app.test_client()


def test_quality_poses_requires_result(client):
    d = client.get("/api/quality_poses").get_json()
    assert d["ok"] is False
    assert "标定" in d["reason"]


def test_quality_poses_geometry(client, tmp_path):
    # 两个朝向相差 ~40° 的板；T 取单位阵，方便直接检查夹角
    result = dict(
        T_cam_lidar=np.eye(4).tolist(),
        K=[[600, 0, 320], [0, 600, 240], [0, 0, 1]],
        scenes=[_scene("bag_a", [0, 0, 1]),
                _scene("bag_b", [np.sin(np.radians(40)), 0, np.cos(np.radians(40))])],
    )
    with open(tmp_path / "calibration.json", "w", encoding="utf-8") as f:
        json.dump(result, f)
    with open(tmp_path / "quality_report.json", "w", encoding="utf-8") as f:
        json.dump(dict(ok=True, verdict="good", issues=[]), f)

    d = client.get("/api/quality_poses").get_json()
    assert d["ok"] is True
    assert len(d["scenes"]) == 2
    assert len(d["pairwise"]) == 1
    assert d["pairwise"][0]["angle_deg"] == pytest.approx(40, abs=0.1)
    assert d["scenes"][0]["min_angle_deg"] == pytest.approx(40, abs=0.1)
    for s in d["scenes"]:
        assert len(s["lidar"]) == len(s["camera"]) == 4
        assert np.linalg.norm(s["normal_camera"]) == pytest.approx(1, abs=1e-6)
        assert np.allclose(s["normal_lidar"], s["normal_camera"])  # T 为单位阵
    assert d["quality"]["verdict"] == "good"


def test_quality_poses_rejects_single_scene(client, tmp_path):
    result = dict(T_cam_lidar=np.eye(4).tolist(),
                  scenes=[_scene("only_one", [0, 0, 1])])
    with open(tmp_path / "calibration.json", "w", encoding="utf-8") as f:
        json.dump(result, f)
    d = client.get("/api/quality_poses").get_json()
    assert d["ok"] is False
    assert "2 个场景" in d["reason"]


def test_quality_view_pages(client):
    page = client.get("/quality_view")
    assert page.status_code == 200
    html = page.get_data(as_text=True)
    assert "btnLidar" in html and "btnCamera" in html
    assert "/api/quality_poses" in html

    main = client.get("/").get_data(as_text=True)
    assert 'data-t="quality"' in main
    assert 'id="qualityFrame"' in main


def test_quality_view_draws_both_sensor_frames(client):
    """雷达系/相机系视图都必须同时画出两套坐标轴，且另一套按外参旋转。"""
    html = client.get("/quality_view").get_data(as_text=True)
    assert 'id="btnAxes"' in html              # 可单独开关
    assert "function frameSpecs()" in html
    assert "groups.root.add(frames());" in html
    # 两个坐标系的原点分别来自 T_cam_lidar 的平移/逆平移
    assert "origin:camOriginLidar()" in html
    assert "origin:radarOriginCamera()" in html
    # 雷达系视图里的相机轴用 R^T；相机系视图里的雷达轴用 R
    assert "rot:v=>vt(Tmat(),v)" in html
    assert "rot:v=>mv(Tmat(),v)" in html
    # 雷达系视图的相机视锥要从相机平面点逆变换回雷达系
    assert "corners.map(p=>toLidar(p))" in html
    # Canvas 2D 回退也画两套轴
    assert "function drawAxes2d()" in html
    assert "drawAxes2d();" in html
    assert "世界原点 = " in html

