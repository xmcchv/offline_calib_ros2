# -*- coding: utf-8 -*-
"""手眼真实 bag 流水线测试：用桩 Reader 验证抽取→检测→求解→API 的编排。

无真实机械臂 bag 时，用消息级桩和合成位姿覆盖数据链路；数学求解精度由
test_hand_eye.py 单独验证。不依赖未入库的 config/ 数据文件。
"""
import json
import os

import numpy as np
import pytest

import config as CFG
import hand_eye_extract as HE
import hand_eye_pipeline as HP
from hand_eye import synthesize


class _Conn:
    def __init__(self, topic, msgtype):
        self.topic, self.msgtype, self.msgcount = topic, msgtype, 0


class _FakeReader:
    """模拟 rosbags Reader：connections + messages() 产生 (conn, t, raw)。"""
    image_topic = "/cam/image"
    pose_topic = "/tf"

    def __init__(self, path):
        self.connections = [
            _Conn(self.image_topic, "sensor_msgs/msg/Image"),
            _Conn(self.pose_topic, "tf2_msgs/msg/TFMessage"),
        ]
        n = 8
        self._msgs = []
        for i in range(n):
            t = (i + 1) * 100_000_000
            self._msgs.append((self.connections[0], t, b"img"))
            self._msgs.append((self.connections[1], t + 2_000_000, b"pose"))

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def messages(self):
        return iter(self._msgs)


def test_pair_poses_nearest_and_tolerance():
    img = np.array([0, 100, 200], np.int64)
    pose = np.array([5, 300], np.int64)
    r = HE.pair_poses(img, pose, tol_ns=10)
    assert r["keep"].tolist() == [True, False, False]
    assert r["pose_idx"][0] == 0
    assert r["dt_ns"][0] == 5
    assert r["offset_ns"] == 5
    empty = HE.pair_poses([], [], 10)
    assert empty["keep"].size == 0


def test_topic_candidates_and_placeholder():
    topics = ["/cam/image_raw", "/camera/image_raw/compressed", "/tf", "/joint_states"]
    assert HE.topic_candidates(topics, "image") == ["/cam/image_raw"]
    assert "/tf" in HE.topic_candidates(topics, "pose")
    assert HE.is_placeholder("/PLACEHOLDER/cam")
    assert not HE.is_placeholder("/tf")


def test_process_bag_with_fake_reader(monkeypatch, tmp_path):
    """占位话题被拒绝；填真实话题后产出 npz + 逐帧 PNG。"""
    monkeypatch.setattr(CFG, "HAND_EYE_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(HE, "Reader", _FakeReader)
    monkeypatch.setattr(HE, "decode_img", lambda raw: np.zeros((24, 32, 3), np.uint8))

    poses = synthesize("eye_in_hand", n_poses=8, noise=0, seed=1)["robot_poses"]
    calls = {"n": 0}

    def fake_pose(raw, msgtype, pose_type, base, tool):
        T = poses[calls["n"] % len(poses)]
        calls["n"] += 1
        return np.asarray(T, float)

    monkeypatch.setattr(HE, "decode_pose", fake_pose)

    placeholder_cfg = dict(image_topic="/PLACEHOLDER/cam", pose_topic="/PLACEHOLDER/tf",
                           pose_type="tf", base_frame="base_link", tool_frame="tool0",
                           pair_tol_ns=100_000_000)
    res = HE.process_bag("fake_bag", bag_root=str(tmp_path), cfg=placeholder_cfg)
    assert res["ok"] is False and "占位符" in res["reason"]

    cfg = dict(placeholder_cfg, image_topic="/cam/image", pose_topic="/tf")
    res = HE.process_bag("fake_bag", bag_root=str(tmp_path), cfg=cfg)
    assert res["ok"] is True, res
    assert res["n_images"] == 8 and res["n_poses"] == 8
    assert res["n_paired"] == 8
    assert os.path.exists(res["npz"])
    assert len(os.listdir(res["image_dir"])) == 8
    d = np.load(res["npz"])
    assert d["imgs"].shape == (8, 24, 32, 3)
    assert d["poses"].shape == (8, 4, 4)
    assert np.allclose(d["poses"][0][:3, 3], poses[0][:3, 3])


def test_process_bag_rejects_joint_states(monkeypatch, tmp_path):
    cfg = dict(image_topic="/cam/image", pose_topic="/joint_states",
               pose_type="joint_states")
    res = HE.process_bag("x", bag_root=str(tmp_path), cfg=cfg)
    assert res["ok"] is False and "正运动学" in res["reason"]


def test_solve_from_bag_with_detected_poses(monkeypatch, tmp_path):
    """桩掉图像检测，验证抽取数据 → 相机位姿 → AX=XB → 结果文件全链路。"""
    import chessboard_calib

    form = "eye_in_hand"
    gen = synthesize(form, n_poses=8, noise=0, seed=7)
    robot, camera = gen["robot_poses"], gen["camera_poses"]
    img_dir = tmp_path / "syn_bag_imgs"
    img_dir.mkdir()
    for i in range(len(robot)):
        np.save(img_dir / f"syn_bag_img_{i:04d}.npy", np.zeros((24, 32, 3), np.uint8))
        # PNG 由 write_png 生成
        from bag_extract import write_png
        write_png(str(img_dir / f"syn_bag_img_{i:04d}.png"),
                  np.zeros((24, 32, 3), np.uint8), 32, 24)
    np.savez_compressed(
        tmp_path / "syn_bag_hand_eye.npz",
        imgs=np.stack([np.zeros((24, 32, 3), np.uint8)] * len(robot)),
        img_idx=np.arange(len(robot)), poses=np.stack(robot),
        img_t=np.arange(len(robot)) * 100_000_000,
        pose_t=np.arange(len(robot)) * 100_000_000,
        dt_ns=np.zeros(len(robot), np.int64))

    def fake_detect(image_path, K, D, pattern, square):
        idx = int(os.path.basename(image_path).split("_")[-1].split(".")[0])
        return dict(ok=True, R=np.asarray(camera[idx])[:3, :3].tolist(),
                    t=np.asarray(camera[idx])[:3, 3].tolist(), err_px=0.3)

    monkeypatch.setattr(chessboard_calib, "detect_board_pose", fake_detect)
    monkeypatch.setattr(CFG, "HAND_EYE_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(HP, "RESULT_JSON", str(tmp_path / "result.json"))

    cfg = dict(target_type="chessboard", pattern=[7, 4], square_m=0.08, min_motion=0)
    res = HP.solve_from_bag("syn_bag", form, cfg)
    assert res["ok"] is True, res
    assert res["n_detected"] == 8
    assert res["n_pairs"] == 7
    assert res["rms_rot_deg"] < 1e-3
    assert res["rms_t_m"] < 1e-5
    assert os.path.exists(HP.RESULT_JSON)
    loaded = HP.load_result()
    assert loaded["ok"] is True
    assert loaded["result"]["bag"] == "syn_bag"


def test_api_hand_eye_bag_routes(monkeypatch, tmp_path):
    """GUI API：配置保存/恢复、bag 话题确认、抽取与求解代理。"""
    from calib_gui import app
    import gui.hand_eye_ext as api

    monkeypatch.setattr(CFG, "HAND_EYE_CONFIG_JSON", str(tmp_path / "hand_eye.json"))
    c = app.test_client()

    cfg = c.get("/api/hand_eye/config").get_json()
    assert cfg["ok"] is True and "/PLACEHOLDER/" in cfg["config"]["image_topic"]
    assert "image_topic" in cfg["placeholders"]

    r = c.post("/api/hand_eye/config", json={
        "image_topic": "/cam/image", "pose_topic": "/tf",
        "camera_info_topic": "/cam/camera_info", "base_frame": "base_link"
    }).get_json()
    assert r["ok"] is True and r["placeholders"] == []
    assert c.get("/api/hand_eye/config").get_json()["config"]["pose_topic"] == "/tf"

    monkeypatch.setattr(api, "list_bags", lambda bag_root=None: ["fake_bag"])
    assert c.get("/api/hand_eye/bags").get_json()["bags"] == ["fake_bag"]

    monkeypatch.setattr(api, "list_bag_topics", lambda name, root=None: [
        dict(topic="/cam/image", type="sensor_msgs/msg/Image", count=8),
        dict(topic="/tf", type="tf2_msgs/msg/TFMessage", count=8),
    ])
    bt = c.post("/api/hand_eye/bag_topics", json={"bag": "fake_bag"}).get_json()
    assert bt["ok"] is True and "/cam/image" in bt["image_candidates"]
    assert "/tf" in bt["pose_candidates"]

    monkeypatch.setattr(api, "process_bag", lambda name, **kw: dict(
        ok=True, bag=name, n_paired=8, n_images=8, n_poses=8,
        img_topic="/cam/image", pose_topic="/tf", clock_offset_ns=0,
        dt_p95_ns=2000000, npz="x.npz", log=["done"]))
    ex = c.post("/api/hand_eye/extract", json={"bag": "fake_bag"}).get_json()
    assert ex["ok"] is True and ex["n_paired"] == 8

    monkeypatch.setattr(api, "solve_from_bag", lambda bag, form, cfg, cb, refine: dict(
        ok=True, bag=bag, form=form, X=np.eye(4).tolist(), n_pairs=7,
        n_detected=8, n_frames=8, err_px_median=0.3,
        rms_rot_deg=0.01, rms_t_m=0.0001, degeneracy="", semantics="test", log=["done"]))
    sv = c.post("/api/hand_eye/solve_bag",
                json={"bag": "fake_bag", "form": "eye_in_hand"}).get_json()
    assert sv["ok"] is True and sv["n_pairs"] == 7

    # 占位话题时拒绝录制
    c.post("/api/hand_eye/config", json={"reset": True})
    rec = c.post("/api/hand_eye/record", json={
        "image_topic": "/PLACEHOLDER/x", "pose_topic": "/PLACEHOLDER/tf"}).get_json()
    assert rec["ok"] is False and "占位符" in rec["error"]
