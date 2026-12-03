"""手眼标定 GUI API 测试：与相机-雷达流水线完全隔离。"""
from calib_gui import app


def test_forms_endpoint():
    d = app.test_client().get("/api/hand_eye/forms").get_json()
    assert d["ok"] is True
    assert set(d["forms"]) == {"eye_in_hand", "eye_to_hand"}
    assert "实验性" in d["note"]


def test_demo_endpoint_both_forms():
    for form in ("eye_in_hand", "eye_to_hand"):
        d = app.test_client().post("/api/hand_eye/demo", json={
            "form": form, "n_poses": 10, "noise": 0.0, "seed": 3,
        }).get_json()
        assert d["ok"] is True
        assert d["experimental"] is True
        assert len(d["robot_poses"]) == 10
        assert len(d["camera_poses"]) == 10
        assert d["rotation_error_deg"] < 1e-4
        assert d["translation_error_m"] < 1e-6
        assert d["degeneracy"] == ""


def test_demo_bad_params():
    c = app.test_client()
    assert c.post("/api/hand_eye/demo", json={"form": "bad"}).get_json()["ok"] is False
    assert c.post("/api/hand_eye/demo", json={"n_poses": 1}).get_json()["ok"] is False
    assert c.post("/api/hand_eye/demo", json={"noise": 0.5}).get_json()["ok"] is False


def test_solve_endpoint_roundtrip():
    c = app.test_client()
    demo = c.post("/api/hand_eye/demo", json={
        "form": "eye_in_hand", "n_poses": 12, "noise": 0.0005, "seed": 2,
    }).get_json()
    r = c.post("/api/hand_eye/solve", json={
        "form": "eye_in_hand",
        "robot_poses": demo["robot_poses"],
        "camera_poses": demo["camera_poses"],
    }).get_json()
    assert r["ok"] is True
    assert r["experimental"] is True
    assert len(r["X"]) == 4 and all(len(row) == 4 for row in r["X"])
    assert r["n_pairs"] == 11
    assert "rotation_error_deg" not in r  # solve 无真值，不返回误差


def test_solve_endpoint_validation():
    c = app.test_client()
    bad = c.post("/api/hand_eye/solve", json={
        "form": "eye_in_hand", "robot_poses": [], "camera_poses": [],
    }).get_json()
    assert bad["ok"] is False
    assert bad["reason"]


def test_page_has_two_pipelines():
    html = app.test_client().get("/").get_data(as_text=True)
    assert 'id="pipeline-calib"' in html
    assert 'id="pipeline-handeye"' in html
    assert 'id="pipelineSelect"' in html
    import re
    m = re.search(r'<div id="pipeline-handeye"[^>]*>', html)
    assert m and "hidden" in m.group(0)  # 默认隐藏，相机-雷达为默认
    m2 = re.search(r'<div id="pipeline-calib"[^>]*>', html)
    assert m2 and "hidden" not in m2.group(0)
    assert html.count('class="stepper"') == 2
