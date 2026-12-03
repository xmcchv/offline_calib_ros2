"""手眼标定 AX=XB 求解器测试（实验性骨架）。

全部基于合成数据，无 ROS/bag 依赖，不写任何标定结果文件。
"""
import numpy as np
import pytest

from hand_eye import (FORM_SEMANTICS, inv_T, is_se3, relative_motions,
                      rotation_geodesic_deg, solve_ax_xb, solve_hand_eye,
                      synthesize, verify)


@pytest.mark.parametrize("form", ["eye_in_hand", "eye_to_hand"])
def test_exact_recovery(form):
    """无噪声：两种形态都精确恢复真值 X。"""
    d = synthesize(form, n_poses=10, noise=0.0, seed=7)
    res = solve_hand_eye(d["robot_poses"], d["camera_poses"], form)
    v = verify(res, d["true_X"])
    assert v["ok"] is True
    assert v["n_pairs"] == 9
    assert v["rotation_error_deg"] < 1e-4
    assert v["translation_error_m"] < 1e-6
    assert v["rms_rot_deg"] < 1e-4
    assert v["rms_t_m"] < 1e-6
    assert v["degeneracy"] == ""
    assert np.allclose(np.asarray(res["X"])[3], [0, 0, 0, 1])


@pytest.mark.parametrize("form", ["eye_in_hand", "eye_to_hand"])
def test_noise_robustness(form):
    """0.5mm/mrad 噪声：误差在实用范围内。"""
    d = synthesize(form, n_poses=12, noise=0.0005, seed=11)
    res = solve_hand_eye(d["robot_poses"], d["camera_poses"], form)
    v = verify(res, d["true_X"])
    assert v["rotation_error_deg"] < 0.5
    assert v["translation_error_m"] < 0.003


def test_semantics_and_pair_construction():
    """两种形态的 X 语义不同；A/B 构造满足 A·X = X·B。"""
    d = synthesize("eye_in_hand", n_poses=6, seed=3)
    X = np.asarray(d["true_X"])
    pairs = relative_motions(d["robot_poses"], d["camera_poses"], "eye_in_hand")
    for A, B in pairs:
        assert np.allclose(A @ X, X @ B, atol=1e-8)
    assert "gripper" in FORM_SEMANTICS["eye_in_hand"]
    assert "base" in FORM_SEMANTICS["eye_to_hand"]


def test_solver_input_validation():
    """非法/不足输入给出明确错误，不静默出结果。"""
    d = synthesize("eye_in_hand", n_poses=4, seed=1)
    with pytest.raises(ValueError, match="至少需要 2 个位姿"):
        relative_motions(d["robot_poses"][:1], d["camera_poses"][:1], "eye_in_hand")
    with pytest.raises(ValueError, match="至少需要 2 组相对运动"):
        solve_ax_xb([(np.eye(4), np.eye(4))])
    with pytest.raises(ValueError, match="数量不一致"):
        relative_motions(d["robot_poses"], d["camera_poses"][:2], "eye_in_hand")
    bad = np.eye(4)
    bad[:3, :3] = np.diag([2, 1, 1])
    with pytest.raises(ValueError, match="不是合法刚体变换"):
        relative_motions([bad, np.eye(4)], d["camera_poses"][:2], "eye_in_hand")
    with pytest.raises(ValueError, match="form 必须是"):
        solve_hand_eye(d["robot_poses"], d["camera_poses"], "bad_form")


def test_degeneracy_detection():
    """旋转轴全部共线时给出警告；轴分散时不误报。"""
    # 所有机器人位姿只绕 Z 轴旋转 → 相对运动轴共线
    from scipy.spatial.transform import Rotation
    robot, camera = [], []
    X = np.array([[0, -1, 0, 0.06], [1, 0, 0, -0.04],
                  [0, 0, 1, 0.11], [0, 0, 0, 1.0]])
    target = np.eye(4)
    target[:3, 3] = [0.3, 0, 0]
    for k in range(8):
        bg = np.eye(4)
        bg[:3, :3] = Rotation.from_rotvec([0, 0, k * 0.3]).as_matrix()
        bg[:3, 3] = [0.1 * k, 0, 0.2]
        ct = inv_T(X) @ inv_T(bg) @ target
        robot.append(bg)
        camera.append(ct)
    res = solve_hand_eye(robot, camera, "eye_in_hand")
    assert res["degeneracy"] != ""

    d = synthesize("eye_in_hand", n_poses=10, seed=5)
    res2 = solve_hand_eye(d["robot_poses"], d["camera_poses"], "eye_in_hand")
    assert res2["degeneracy"] == ""


def test_inv_T_and_is_se3():
    from scipy.spatial.transform import Rotation
    T = np.eye(4)
    T[:3, :3] = Rotation.from_rotvec([0.2, -0.3, 0.4]).as_matrix()
    T[:3, 3] = [0.1, -0.2, 0.3]
    assert is_se3(T)
    assert np.allclose(inv_T(T) @ T, np.eye(4), atol=1e-10)
    assert rotation_geodesic_deg(T[:3, :3], T[:3, :3]) < 1e-8
