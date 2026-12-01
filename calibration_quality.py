"""标定质量诊断：视角覆盖、残差系统偏差、外参不确定度。

标定给出一个 RMSE 数字，但无法回答「这个结果可信吗」。本模块从已有结果
（每场景 4 对雷达/相机圆心 + 最终外参）计算三类诊断：

1. **视角覆盖**：各场景板面法向的夹角分布。法向过于集中时旋转/平移耦合，
   外参在数学上退化，即使 RMSE 很小也不可信。
2. **残差系统偏差**：残差均值向量与随机噪声的比例。显著非零说明存在
   系统性误差（圆心提取偏差、时间不同步、畸变模型不匹配）。
3. **外参不确定度**：bootstrap 重采样估计位置/旋转标准差。

不依赖原始数据或 bag，只消费 calibration.json 的 result dict。
"""
import numpy as np
from scipy.spatial.transform import Rotation

from calibrate import svd_rigid


def _plane_normal(pts):
    """最小二乘平面法向（相机系），翻正使 z 分量为正。"""
    pts = np.asarray(pts, float)
    c = pts.mean(0)
    _, _, vh = np.linalg.svd(pts - c, full_matrices=False)
    n = vh[-1]
    if n[2] < 0:
        n = -n
    return n / np.linalg.norm(n)


def _view_coverage(scenes):
    normals = []
    for s in scenes:
        cam = np.asarray(s["camera"], float)
        if len(cam) >= 3:
            normals.append(_plane_normal(cam))
    if len(normals) < 2:
        return dict(n_scenes=len(normals), min_angle_deg=None, max_angle_deg=None,
                    isotropy=None, pairwise_angles_deg=[], degenerate=True,
                    reason="有效视角少于 2 个，无法评估法向覆盖")

    angles = []
    for i in range(len(normals)):
        for j in range(i + 1, len(normals)):
            cos = float(np.clip(np.dot(normals[i], normals[j]), -1, 1))
            angles.append(float(np.degrees(np.arccos(cos))))
    # 法向单位向量协方差的各向同性：越接近 1 分布越均匀，越接近 0 越退化
    M = np.asarray(normals)
    eig = np.linalg.eigvalsh(np.cov(M.T))
    isotropy = float(eig[0] / eig[-1]) if eig[-1] > 1e-12 else 0.0
    lo, hi = min(angles), max(angles)
    # 相机系板面法向天然集中在上半球，isotropy 不会接近 1；
    # 主判据用最小夹角，isotropy 只在几乎完全重合时触发。
    degenerate = bool(lo < 15.0 or isotropy < 1e-4)
    return dict(n_scenes=len(normals), min_angle_deg=round(lo, 2),
                max_angle_deg=round(hi, 2), isotropy=round(isotropy, 4),
                pairwise_angles_deg=[round(a, 2) for a in angles],
                degenerate=degenerate,
                reason=("视角法向过于集中，旋转/平移耦合，外参可能退化"
                        if degenerate else None))


def _residual_stats(scenes, T):
    L = np.vstack([np.asarray(s["lidar"], float) for s in scenes])
    C = np.vstack([np.asarray(s["camera"], float) for s in scenes])
    R, t = T[:3, :3], T[:3, 3]
    res = L @ R.T + t - C
    per = []
    off = 0
    for s in scenes:
        n = len(s["lidar"])
        r = res[off:off + n]
        per.append(round(float(np.sqrt(np.mean(np.sum(r ** 2, axis=1)))), 6))
        off += n
    mean_vec = res.mean(0)
    std = float(np.std(res))
    n = len(res)
    # 均值的标准误尺度：随机噪声下 mean_vec 应在 std/sqrt(n) 量级
    bias_ratio = float(np.linalg.norm(mean_vec) / (std / np.sqrt(n))) if std > 1e-12 else 0.0
    return dict(global_rms_m=round(float(np.sqrt(np.mean(np.sum(res ** 2, axis=1)))), 6),
                per_scene_rms_m=per, mean_vector_m=[round(float(x), 6) for x in mean_vec],
                bias_ratio=round(bias_ratio, 2), systematic_bias=bool(bias_ratio > 3.0),
                reason=("残差均值显著非零，存在系统偏差（圆心提取/时间同步/畸变）"
                        if bias_ratio > 3.0 else None))


def _bootstrap_uncertainty(scenes, sigma, T_ref=None, n_boot=500, seed=42):
    L = np.vstack([np.asarray(s["lidar"], float) for s in scenes])
    C = np.vstack([np.asarray(s["camera"], float) for s in scenes])
    R_ref = np.eye(3) if T_ref is None else np.asarray(T_ref, float)[:3, :3]
    rng = np.random.default_rng(seed)
    ts, rotvecs = [], []
    for _ in range(n_boot):
        # 对相机系圆心加各向同性噪声，等价于对观测点抖动
        Rb, tb, _ = svd_rigid(L, C + rng.normal(0, sigma, size=C.shape))
        ts.append(tb)
        # 旋转偏差必须相对参考外参，不能用 Rb 相对单位阵（那测的是标定本身
        # 的绝对旋转，会把真实姿态当成不确定度）
        rotvecs.append(Rotation.from_matrix(Rb @ R_ref.T).as_rotvec())
    ts = np.asarray(ts)
    rotvecs = np.asarray(rotvecs)
    return dict(position_sigma_m=round(float(np.sqrt(np.sum(ts.std(0) ** 2))), 6),
                rotation_sigma_deg=round(float(np.degrees(
                    np.sqrt(np.sum(rotvecs.std(0) ** 2)))), 3),
                n_bootstrap=int(n_boot), noise_sigma_m=float(sigma))


def diagnose(result, n_boot=500, seed=42):
    """返回质量诊断 dict；输入为 calibration.json 的完整 result。"""
    scenes = result.get("scenes") or []
    if len(scenes) < 2:
        return dict(ok=False, reason="至少需要 2 个场景才能诊断", n_scenes=len(scenes))

    T = np.asarray(result["T_cam_lidar"], float)
    view = _view_coverage(scenes)
    resid = _residual_stats(scenes, T)
    sigma = max(float(result.get("rmse_m", 0.0)), 1e-6)
    unc = _bootstrap_uncertainty(scenes, sigma, T_ref=T, n_boot=n_boot, seed=seed)

    issues = []
    if view["degenerate"]:
        issues.append(view["reason"])
    if resid["systematic_bias"]:
        issues.append(resid["reason"])
    if unc["position_sigma_m"] > 0.01:
        issues.append(f"平移不确定度偏大 ({unc['position_sigma_m']*1000:.1f} mm)")
    if unc["rotation_sigma_deg"] > 1.0:
        issues.append(f"旋转不确定度偏大 ({unc['rotation_sigma_deg']:.2f}°)")

    if not issues:
        verdict = "good"
    elif view["degenerate"] or resid["systematic_bias"]:
        verdict = "poor"
    else:
        verdict = "warning"

    return dict(ok=True, verdict=verdict, n_scenes=len(scenes),
                n_pairs=int(result.get("n_pairs", 0)),
                view_coverage=view, residuals=resid, uncertainty=unc,
                issues=issues)


def summarize(diag):
    """一行摘要，供 CLI / GUI 日志显示。"""
    if not diag.get("ok"):
        return f"质量诊断不可用: {diag.get('reason')}"
    v, u = diag["verdict"], diag["uncertainty"]
    return (f"质量 {v}: 视角夹角 {diag['view_coverage']['min_angle_deg']}~"
            f"{diag['view_coverage']['max_angle_deg']}°, "
            f"σ_t={u['position_sigma_m']*1000:.2f}mm, "
            f"σ_R={u['rotation_sigma_deg']:.3f}°"
            + (" | " + "; ".join(diag["issues"]) if diag["issues"] else ""))
