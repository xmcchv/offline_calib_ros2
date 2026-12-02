"""方法 C 独立配置测试：靶标默认值 / method_c 覆盖 / API 改完即测。

所有测试在临时 settings.json 上进行，不污染用户真实配置。
"""
import base64

import numpy as np
import pytest

import config as CFG


@pytest.fixture
def isolated_settings(tmp_path, monkeypatch):
    """把 SETTINGS_JSON 指到临时文件，测试结束自动还原。"""
    path = tmp_path / "settings.json"
    path.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(CFG, "SETTINGS_JSON", str(path))
    return path


def test_default_from_target(isolated_settings):
    c = CFG.load_method_c_config()
    assert c["saved"] is False
    assert c["geometry"]["DELTA_WIDTH_CIRC"] == pytest.approx(0.5)
    assert c["geometry"]["CIRCLE_RADIUS"] == pytest.approx(0.12)
    assert c["geometry"]["ARUCO_IDS"] == [1, 2, 4, 3]
    assert c["detection"]["otsu_bins"] == 128
    assert len(c["detection"]) == 11


def test_save_and_reset(isolated_settings):
    CFG.set_method_c_config({"geometry": {"CIRCLE_RADIUS": 0.13},
                             "detection": {"voxel_leaf": 0.02}})
    c = CFG.load_method_c_config()
    assert c["saved"] is True
    assert c["geometry"]["CIRCLE_RADIUS"] == pytest.approx(0.13)
    assert c["geometry"]["DELTA_WIDTH_CIRC"] == pytest.approx(0.5)  # 未覆盖项保留默认
    assert c["detection"]["voxel_leaf"] == pytest.approx(0.02)
    CFG.reset_method_c_config()
    c = CFG.load_method_c_config()
    assert c["saved"] is False
    assert c["geometry"]["CIRCLE_RADIUS"] == pytest.approx(0.12)


def test_sections_save_and_reset_independently(isolated_settings):
    """规格与检测参数分块保存/恢复，互不影响。"""
    CFG.set_method_c_config({"detection": {"voxel_leaf": 0.02}})
    CFG.set_method_c_config({"geometry": {"CIRCLE_RADIUS": 0.13}})  # 只提交规格
    c = CFG.load_method_c_config()
    assert c["geometry_saved"] is True and c["detection_saved"] is True
    assert c["geometry"]["CIRCLE_RADIUS"] == pytest.approx(0.13)
    assert c["detection"]["voxel_leaf"] == pytest.approx(0.02)

    c = CFG.reset_method_c_config("geometry")  # 只恢复规格
    assert c["geometry_saved"] is False
    assert c["detection_saved"] is True
    assert c["geometry"]["CIRCLE_RADIUS"] == pytest.approx(0.12)
    assert c["detection"]["voxel_leaf"] == pytest.approx(0.02)

    c = CFG.reset_method_c_config("detection")  # 只恢复检测参数
    assert c["saved"] is False
    assert c["detection"]["voxel_leaf"] == pytest.approx(0.05)


def test_independent_from_method_a_b(isolated_settings):
    """method_c 覆盖不影响 method_a 的 geometry 与 method_b。"""
    CFG.set_method_c_config({"geometry": {"CIRCLE_RADIUS": 0.2}})
    assert CFG.load_method_c_config()["geometry"]["CIRCLE_RADIUS"] == pytest.approx(0.2)
    # settings 里没有顶层 geometry 被写入
    s = CFG.load_settings()
    assert "geometry" not in s
    assert "method_b" not in s


def test_api_config_roundtrip(isolated_settings):
    from calib_gui import app
    c = app.test_client()
    d = c.get("/api/ring_ext/config").get_json()
    assert d["ok"] and d["saved"] is False
    d = c.post("/api/ring_ext/config", json={
        "geometry": {"CIRCLE_RADIUS": 0.11},
        "detection": {"min_cluster_points": 15},
    }).get_json()
    assert d["ok"] and d["saved"] is True
    d = c.get("/api/ring_ext/config").get_json()
    assert d["geometry"]["CIRCLE_RADIUS"] == pytest.approx(0.11)
    assert d["detection"]["min_cluster_points"] == 15
    d = c.post("/api/ring_ext/config", json={"reset": True}).get_json()
    assert d["saved"] is False


def test_api_section_reset(isolated_settings):
    """API 分块 reset：reset 传字符串时只清对应子块。"""
    from calib_gui import app
    c = app.test_client()
    c.post("/api/ring_ext/config", json={
        "geometry": {"CIRCLE_RADIUS": 0.13},
        "detection": {"voxel_leaf": 0.02},
    })
    d = c.get("/api/ring_ext/config").get_json()
    assert d["geometry_saved"] is True and d["detection_saved"] is True

    d = c.post("/api/ring_ext/config", json={"reset": "geometry"}).get_json()
    assert d["geometry_saved"] is False and d["detection_saved"] is True
    assert d["geometry"]["CIRCLE_RADIUS"] == pytest.approx(0.12)
    assert d["detection"]["voxel_leaf"] == pytest.approx(0.02)


def test_api_detect_with_form_overrides(isolated_settings):
    """合成高反环：API 接受表单覆盖参数并检出 4 个圆心。"""
    from calib_gui import app
    rng = np.random.default_rng(42)
    dw, dh, r = 0.5, 0.39, 0.12
    true = np.array([[-dw/2, dh/2, 0], [dw/2, dh/2, 0],
                     [dw/2, -dh/2, 0], [-dw/2, -dh/2, 0]])
    pts, it = [], []
    for ctr in true:
        th = rng.uniform(0, 2*np.pi, 400)
        rr = r + rng.normal(0, 0.002, 400)
        pts.append(np.column_stack([ctr[0]+rr*np.cos(th),
                                    ctr[1]+rr*np.sin(th), np.zeros(400)]))
        it.append(rng.uniform(180, 220, 400))
    bg = np.column_stack([rng.uniform(-0.8, 0.8, 3000),
                          rng.uniform(-0.7, 0.7, 3000), np.zeros(3000)])
    pts.append(bg)
    it.append(rng.uniform(90, 110, 3000))
    cloud = np.column_stack([np.vstack(pts), np.concatenate(it)]).astype(np.float32)
    payload = {"cloud": base64.b64encode(cloud.tobytes()).decode(), "n_cols": 4,
               "detection": {"voxel_leaf": 0.02, "cluster_tolerance": 0.06,
                             "min_cluster_points": 20}}
    r = app.test_client().post("/api/ring_ext/detect", json=payload).get_json()
    assert r["ok"] is True, r.get("reason")
    assert len(r["centers"]) == 4
    errs = [min(np.linalg.norm(true - np.array(p), axis=1)) for p in r["centers"]]
    assert max(errs) < 0.003
