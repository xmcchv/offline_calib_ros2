# -*- coding: utf-8 -*-
"""手眼标定 AX = XB 求解器（实验性，骨架 + 合成数据验证）。

本模块只处理"机器人位姿 + 相机观测靶标位姿"的纯数学求解，不读 bag、
不做靶标检测、不写任何结果文件。两种手眼形态共用同一个 AX=XB 求解器，
差别只在相对运动的构造顺序与 X 的语义：

约定：T_ab 表示 b 系到 a 系的变换（p_a = T_ab · p_b），与项目其余部分一致。

eye-in-hand（相机装在末端，靶标固定在基座）：
    robot_i = T_base_gripper^i，camera_i = T_cam_target^i
    X = T_gripper_cam（相机相对末端）
    A_i = inv(T_bg^j) · T_bg^i， B_i = T_ct^j · inv(T_ct^i)

eye-to-hand（相机固定，靶标装在末端）：
    robot_i = T_base_gripper^i，camera_i = T_cam_target^i
    X = T_base_cam（相机相对基座）
    A_i = T_bg^i · inv(T_bg^j)， B_i = T_ct^i · inv(T_ct^j)

求解流程：
    1. 旋转：Park-Martin 四元数线性解（堆叠 (Q(qA)-Q'(qB))qX=0，取最小奇异向量）
    2. 平移：(R_A - I)·t_X = R_X·t_B - t_A，线性最小二乘
    3. 可选：scipy least_squares 在 SE(3) 上精修，残差为 log(A·X·inv(B)·inv(X))

可观测性：至少需要 2 组转轴不平行的相对运动；旋转轴全平行时 X 绕该轴的
分量不可观测，会给出 degeneracy 警告。

用法：
    from hand_eye import solve_hand_eye, synthesize
    demo = synthesize("eye_in_hand", n_poses=12, noise=0.001, seed=0)
    res = solve_hand_eye(demo["robot_poses"], demo["camera_poses"], "eye_in_hand")
    print(res["X"], res["rotation_error_deg"], res["translation_error_m"])
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

EPS = 1e-12

FORM_SEMANTICS = {
    "eye_in_hand": "T_gripper_cam（相机相对机器人末端）",
    "eye_to_hand": "T_base_cam（相机相对机器人基座）",
}


# ---------------- 基础工具 ----------------

def is_se3(M):
    """粗检 4×4 变换矩阵是否合法（旋转正交、齐次行正确）。"""
    a = np.asarray(M, float)
    if a.shape != (4, 4):
        return False
    if not np.allclose(a[3], [0, 0, 0, 1], atol=1e-6):
        return False
    R = a[:3, :3]
    return bool(np.allclose(R.T @ R, np.eye(3), atol=1e-5) and
                abs(np.linalg.det(R) - 1.0) < 1e-5)


def inv_T(T):
    """刚体变换求逆（比 np.linalg.inv 稳）。"""
    T = np.asarray(T, float)
    R, t = T[:3, :3], T[:3, 3]
    out = np.eye(4)
    out[:3, :3] = R.T
    out[:3, 3] = -R.T @ t
    return out


def T_from_Rt(R, t):
    T = np.eye(4)
    T[:3, :3] = np.asarray(R, float).reshape(3, 3)
    T[:3, 3] = np.asarray(t, float).reshape(3)
    return T


def rotvec_to_T(rvec, t):
    return T_from_Rt(Rotation.from_rotvec(np.asarray(rvec, float)).as_matrix(), t)


def quat_from_R(R):
    """旋转矩阵 → 单位四元数 [w, x, y, z]（Hamilton）。"""
    R = np.asarray(R, float)
    tr = np.trace(R)
    if tr > 0:
        s = 2 * np.sqrt(tr + 1.0)
        q = np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s,
                      (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        q = np.array([(R[2, 1] - R[1, 2]) / s, 0.25 * s,
                      (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s])
    elif R[1, 1] > R[2, 2]:
        s = 2 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        q = np.array([(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s,
                      0.25 * s, (R[1, 2] + R[2, 1]) / s])
    else:
        s = 2 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        q = np.array([(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s,
                      (R[1, 2] + R[2, 1]) / s, 0.25 * s])
    n = np.linalg.norm(q)
    return q / n if n > EPS else np.array([1.0, 0, 0, 0])


def _Q_left(a):
    """四元数左乘矩阵：a ⊗ b = Q_left(a) · b。"""
    w, x, y, z = a
    return np.array([[w, -x, -y, -z],
                     [x,  w, -z,  y],
                     [y,  z,  w, -x],
                     [z, -y,  x,  w]])


def _Q_right(b):
    """四元数右乘矩阵：a ⊗ b = Q_right(b) · a。"""
    w, x, y, z = b
    return np.array([[w, -x, -y, -z],
                     [x,  w,  z, -y],
                     [y, -z,  w,  x],
                     [z,  y, -x,  w]])


def rotation_geodesic_deg(R1, R2):
    """两个旋转矩阵之间的测地角（度）。"""
    E = np.asarray(R1, float).T @ np.asarray(R2, float)
    c = (np.trace(E) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


# ---------------- 相对运动构造 ----------------

def relative_motions(robot_poses, camera_poses, form="eye_in_hand"):
    """由两个位姿序列构造 (A_i, B_i) 对，满足 A_i·X = X·B_i。

    robot_poses / camera_poses 均为 4×4 变换列表，长度相同且 ≥2。
    """
    if form not in FORM_SEMANTICS:
        raise ValueError("form 必须是 eye_in_hand 或 eye_to_hand")
    r = [_as_T(x) for x in robot_poses]
    c = [_as_T(x) for x in camera_poses]
    if len(r) != len(c):
        raise ValueError("机器人位姿与相机位姿数量不一致")
    if len(r) < 2:
        raise ValueError("至少需要 2 个位姿（1 组相对运动）")
    pairs = []
    for i in range(len(r) - 1):
        bg_i, bg_j = r[i], r[i + 1]
        ct_i, ct_j = c[i], c[i + 1]
        if form == "eye_in_hand":
            A = inv_T(bg_j) @ bg_i
            B = ct_j @ inv_T(ct_i)
        else:
            A = bg_i @ inv_T(bg_j)
            B = ct_i @ inv_T(ct_j)
        pairs.append((A, B))
    return pairs


def _as_T(x):
    a = np.asarray(x, float)
    if a.shape != (4, 4):
        raise ValueError("位姿必须是 4×4 变换矩阵（行优先列表）")
    if not is_se3(a):
        raise ValueError("位姿矩阵不是合法刚体变换（旋转需正交、齐次行 0 0 0 1）")
    return a


# ---------------- AX=XB 求解 ----------------

def solve_ax_xb(pairs, refine=True):
    """解 A_i·X = X·B_i，返回 X（4×4）与诊断信息。"""
    pairs = [(_as_T(A), _as_T(B)) for A, B in pairs]
    if len(pairs) < 2:
        raise ValueError("至少需要 2 组相对运动才能求解（1 组不足以约束 6 自由度）")

    # --- 1. Park-Martin 四元数线性解：Q(qA)qX - Q'(qB)qX = 0 ---
    M = np.vstack([_Q_left(quat_from_R(A[:3, :3])) -
                   _Q_right(quat_from_R(B[:3, :3])) for A, B in pairs])
    _, s, Vt = np.linalg.svd(M)
    q = Vt[-1]
    if q[0] < 0:
        q = -q
    R_x = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()

    # --- 2. 平移线性最小二乘 ---
    rows, rhs = [], []
    for A, B in pairs:
        rows.append(A[:3, :3] - np.eye(3))
        rhs.append(R_x @ B[:3, 3] - A[:3, 3])
    t_x = np.linalg.lstsq(np.vstack(rows), np.vstack(rhs).reshape(-1), rcond=None)[0].reshape(3)

    # --- 3. SE(3) 非线性精修 ---
    X0 = T_from_Rt(R_x, t_x)
    if refine:
        x0 = np.concatenate([Rotation.from_matrix(R_x).as_rotvec(), t_x])

        def residual(p):
            X = rotvec_to_T(p[:3], p[3:6])
            out = []
            for A, B in pairs:
                E = A @ X @ inv_T(B) @ inv_T(X)
                out.extend(Rotation.from_matrix(E[:3, :3]).as_rotvec())
                out.extend(E[:3, 3])
            return np.asarray(out)

        sol = least_squares(residual, x0, method="lm", max_nfev=300)
        if np.linalg.norm(sol.fun) <= np.linalg.norm(residual(x0)):
            X = rotvec_to_T(sol.x[:3], sol.x[3:6])
        else:
            X = X0
    else:
        X = X0

    # --- 诊断 ---
    rvecs = []
    for A, _ in pairs:
        rv = Rotation.from_matrix(A[:3, :3]).as_rotvec()
        n = np.linalg.norm(rv)
        if n > 1e-6:
            rvecs.append(rv / n)
    degeneracy = ""
    if len(rvecs) >= 2:
        # 退化 = 所有旋转轴近似共线（秩亏），而非仅两轴接近。
        # 用轴集合的 SVD 最小/最大奇异值比判断，比值→0 表示轴张成空间降维。
        _, sv, _ = np.linalg.svd(np.array(rvecs))
        rank_ratio = float(sv[-1] / sv[0]) if sv[0] > EPS else 0.0
        if rank_ratio < 0.05:
            degeneracy = ("机器人相对运动的旋转轴近似共线（秩比 %.3f），"
                          "X 绕该轴的分量不可观测，请增大姿态差异" % rank_ratio)
    residuals = [A @ X @ inv_T(B) @ inv_T(X) for A, B in pairs]
    rms_rot = np.sqrt(np.mean([np.sum(Rotation.from_matrix(E[:3, :3]).as_rotvec() ** 2)
                               for E in residuals]))
    rms_t = np.sqrt(np.mean([np.sum(E[:3, 3] ** 2) for E in residuals]))
    return dict(X=X, n_pairs=len(pairs), rms_rot_rad=float(rms_rot),
                rms_t_m=float(rms_t), degeneracy=degeneracy,
                singular_values=s.tolist(), refined=bool(refine))


def solve_hand_eye(robot_poses, camera_poses, form="eye_in_hand", refine=True):
    """完整手眼求解：构造相对运动 → 解 AX=XB → 输出诊断。"""
    pairs = relative_motions(robot_poses, camera_poses, form)
    res = solve_ax_xb(pairs, refine=refine)
    return dict(ok=True, form=form, semantics=FORM_SEMANTICS[form],
                X=res["X"].round(8).tolist(), n_pairs=res["n_pairs"],
                rms_rot_deg=float(np.degrees(res["rms_rot_rad"])),
                rms_t_m=res["rms_t_m"], degeneracy=res["degeneracy"],
                refined=res["refined"])


# ---------------- 合成数据（验证 / 演示） ----------------

def synthesize(form="eye_in_hand", n_poses=12, noise=0.0, seed=0, true_X=None):
    """生成已知真值的合成手眼数据。

    robot_poses = T_base_gripper 序列；camera_poses = T_cam_target 序列。
    noise 为位姿各分量（旋转 rotvec 弧度 + 平移米）的高斯噪声标准差。
    返回 dict 含 robot_poses / camera_poses / true_X / target_pose / true_X_semantics。
    """
    if form not in FORM_SEMANTICS:
        raise ValueError("form 必须是 eye_in_hand 或 eye_to_hand")
    if n_poses < 2:
        raise ValueError("n_poses 至少为 2")
    rng = np.random.default_rng(seed)
    X = np.asarray(true_X, float) if true_X is not None else np.array([
        [0.0, -1.0,  0.0,  0.06],
        [1.0,  0.0,  0.0, -0.04],
        [0.0,  0.0,  1.0,  0.11],
        [0.0,  0.0,  0.0,  1.0]])
    if not is_se3(X):
        raise ValueError("true_X 不是合法刚体变换")

    # 靶标相对固定坐标的位姿：eye-in-hand 固定在 base，eye-to-hand 固定在 gripper
    target = np.eye(4)
    target[:3, 3] = [0.35, -0.20, 0.05]
    target[:3, :3] = Rotation.from_rotvec([0.15, -0.1, 0.2]).as_matrix()

    robot, camera = [], []
    bg = np.eye(4)
    for k in range(n_poses):
        # 相对旋转轴用 Fibonacci 球面均匀分布（含反号也分散），累加成绝对位姿
        if k > 0:
            z = 1.0 - 2.0 * k / max(n_poses, 2)
            rxy = np.sqrt(max(0.0, 1.0 - z * z))
            phi = k * 2.39996  # 黄金角
            axis = np.array([rxy * np.cos(phi), rxy * np.sin(phi), z])
            rel = rotvec_to_T(axis * (0.4 + 0.15 * (k % 3)),
                              [0.12 * np.cos(k * 0.5), 0.10 * np.sin(k * 0.5),
                               0.06 * np.cos(k * 0.3)])
            bg = bg @ rel

        if form == "eye_in_hand":
            # T_base_target = T_bg · X · T_ct  →  T_ct = inv(X) · inv(T_bg) · T_base_target
            ct = inv_T(X) @ inv_T(bg) @ target
        else:
            # T_ct = inv(X) · T_bg · T_gripper_target
            ct = inv_T(X) @ bg @ target

        bg_out, ct_out = bg, ct
        if noise > 0:
            bg_out = rotvec_to_T(Rotation.from_matrix(bg[:3, :3]).as_rotvec() +
                                 rng.normal(0, noise, 3),
                                 bg[:3, 3] + rng.normal(0, noise, 3))
            ct_out = rotvec_to_T(Rotation.from_matrix(ct[:3, :3]).as_rotvec() +
                                 rng.normal(0, noise, 3),
                                 ct[:3, 3] + rng.normal(0, noise, 3))
        robot.append(bg_out)
        camera.append(ct_out)

    return dict(form=form, robot_poses=robot, camera_poses=camera,
                true_X=X.tolist(), true_X_semantics=FORM_SEMANTICS[form],
                target_pose=target.tolist(), noise=noise, seed=seed)


def verify(res, true_X):
    """给求解结果附上相对真值的旋转/平移误差。"""
    X = np.asarray(res["X"], float)
    T = np.asarray(true_X, float)
    out = dict(res)
    out["rotation_error_deg"] = rotation_geodesic_deg(X[:3, :3], T[:3, :3])
    out["translation_error_m"] = float(np.linalg.norm(X[:3, 3] - T[:3, 3]))
    return out
