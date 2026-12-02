"""方法 C：高反圆环靶标的雷达侧检测（实验性）。

移植自 FAST-Calib2 (hku-mars/FAST-Calib, fast-calib2 分支) 的强度路线：
  1. Otsu(128 bin) + 前景 15 分位 + 相对高位 otsu+0.55×(max−otsu) 取最大 → 强度阈值；
  2. 体素内保留最高强度点（避免平均强度稀释高反环）；
  3. 高反点欧氏聚类 → 候选圆环；
  4. 代数初值 + Huber IRLS 圆拟合；
  5. 半径容差 / 拟合残差 / 0.5×0.4m 矩形几何筛选 → 4 个圆心。

与镂空圆孔板（lidar_detect.py 的边界法）互斥：这里依赖板上有高反材料，
从强度分离环点，圆心仍靠拟合（不是只靠阈值）。

设计原则：
  - 全部纯函数，输入 ndarray 与显式参数，便于合成数据验证；
  - 参数由靶标定义的 detection 块注入，真实数据到位后只需调 JSON，不改代码；
  - 不修改 config.CFG.*，不产生副作用。
"""
import numpy as np


# ---------------- 强度阈值 ----------------
def high_intensity_threshold(intensities, bins=128, foreground_q=0.15,
                             relative_high_w=0.55, min_points=20):
    """返回 (threshold, info)；info 含 otsu / p15 / p92 / relative_high / min / max。

    失败（点数不足或强度无变化）时 threshold=None，由调用方给出明确原因。
    """
    v = np.asarray(intensities, float).ravel()
    v = v[np.isfinite(v)]
    if v.size < min_points:
        return None, dict(reason=f"强度点不足: {v.size} < {min_points}")
    lo, hi = float(v.min()), float(v.max())
    if hi - lo < 1e-3:
        return None, dict(reason="强度无变化，无法 Otsu 分割")

    hist, edges = np.histogram(v, bins=bins, range=(lo, hi))
    hist = hist.astype(float)
    total = hist.sum()
    w0 = np.cumsum(hist)
    w1 = total - w0
    s0 = np.cumsum(hist * np.arange(bins))
    s_total = s0[-1]
    valid = (w0 > 0) & (w1 > 0)
    var = np.zeros(bins)
    var[valid] = w0[valid] * w1[valid] * (
        (s0[valid] / w0[valid]) - ((s_total - s0[valid]) / w1[valid])) ** 2
    best = int(np.argmax(var))
    otsu = lo + (hi - lo) * best / (bins - 1)

    fg = v[v >= otsu]
    if fg.size < min_points:
        return None, dict(reason=f"Otsu 前景点不足: {fg.size} < {min_points}")
    fg_low = float(np.percentile(fg, foreground_q * 100))
    p92 = float(np.percentile(v, 92))
    rel_high = otsu + relative_high_w * (hi - otsu)
    th = max(otsu, fg_low, rel_high)
    info = dict(otsu=round(float(otsu), 4), foreground_p15=round(fg_low, 4),
                p92=round(p92, 4), relative_high=round(float(rel_high), 4),
                threshold=round(float(th), 4), min=round(lo, 4), max=round(hi, 4),
                n_points=int(v.size))
    return float(th), info


# ---------------- 体素保留最高强度 ----------------
def voxel_max_intensity(points, intensities, leaf):
    """每个体素保留强度最高的原始点（不平均），返回 (pts, inten)。"""
    pts = np.asarray(points, float).reshape(-1, 3)
    it = np.asarray(intensities, float).ravel()
    keys = np.floor(pts / float(leaf)).astype(np.int64)
    _, inv = np.unique(keys, axis=0, return_inverse=True)
    n = int(inv.max()) + 1
    best = np.full(n, -np.inf)
    best_idx = np.zeros(n, int)
    for i, k in enumerate(inv):
        if it[i] > best[k]:
            best[k] = it[i]
            best_idx[k] = i
    idx = np.sort(best_idx)
    return pts[idx], it[idx]


# ---------------- 欧氏聚类 ----------------
def cluster_points(pts, tolerance=0.08, min_points=30):
    """无 scipy 依赖的并查集式欧氏聚类（用体素邻域近似，足够环形簇）。"""
    from scipy import spatial
    p = np.asarray(pts, float).reshape(-1, 3)
    if len(p) == 0:
        return []
    tree = spatial.cKDTree(p)
    pairs = tree.query_pairs(float(tolerance), output_type="ndarray")
    parent = np.arange(len(p))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b in pairs:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra
    groups = {}
    for i in range(len(p)):
        groups.setdefault(find(i), []).append(i)
    return [p[idx] for idx in groups.values() if len(idx) >= int(min_points)]


# ---------------- 圆拟合 ----------------
def fit_circle_irls(xy, huber_delta=0.02, n_iter=20):
    """代数初值 + Huber IRLS 圆拟合，返回 (cx, cy, r, rms)。"""
    q = np.asarray(xy, float).reshape(-1, 2)
    if len(q) < 8:
        return None
    x, y = q[:, 0], q[:, 1]
    A = np.column_stack([x, y, np.ones(len(q))])
    b = -(x * x + y * y)
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy = -0.5 * sol[0], -0.5 * sol[1]
    r2 = cx * cx + cy * cy - sol[2]
    if not np.isfinite(r2) or r2 <= 0:
        return None
    r = float(np.sqrt(r2))
    for _ in range(int(n_iter)):
        dx, dy = cx - x, cy - y
        d = np.hypot(dx, dy)
        good = d > 1e-8
        if not good.any():
            return None
        resid = d - r
        w = np.where(np.abs(resid) <= huber_delta, 1.0,
                     huber_delta / np.maximum(np.abs(resid), 1e-12))
        J = np.column_stack([dx / d, dy / d, -np.ones(len(q))])
        H = (J * w[:, None]).T @ J
        g = (J * w[:, None]).T @ resid
        try:
            step = np.linalg.solve(H, -g)
        except np.linalg.LinAlgError:
            return None
        if not np.all(np.isfinite(step)):
            return None
        cx, cy, r = cx + step[0], cy + step[1], r + step[2]
        if r <= 0 or not np.isfinite(r):
            return None
        if np.linalg.norm(step) < 1e-7:
            break
    resid = np.hypot(x - cx, y - cy) - r
    rms = float(np.sqrt(np.mean(resid ** 2)))
    return float(cx), float(cy), float(r), rms


# ---------------- 几何筛选 ----------------
def _rectangle_err(centers, dw, dh):
    """4 个圆心与 dw×dh 矩形的吻合误差；dw/dh 为圆心距全距。"""
    from itertools import permutations
    c = np.asarray(centers, float).reshape(-1, 2)
    if len(c) != 4:
        return np.inf
    best = np.inf
    for perm in permutations(range(4)):
        q = c[list(perm)]
        # 按环序 0-1-2-3：01 与 23 为两条宽边，12 与 30 为两条高边
        w = (np.hypot(*(q[1] - q[0])) + np.hypot(*(q[3] - q[2]))) / 2.0
        h = (np.hypot(*(q[2] - q[1])) + np.hypot(*(q[0] - q[3]))) / 2.0
        err = abs(w - dw) + abs(h - dh)
        best = min(best, err)
    return float(best)


def detect_ring_centers(cloud, roi=None, dw=None, dh=None, radius=None,
                        det_cfg=None, verbose=False):
    """从点云检测 4 个高反圆环圆心（雷达系）。

    cloud: (N,≥4) [x,y,z,intensity,...]；roi: 6 元组或 None。
    dw/dh/radius: 圆心距全尺寸与环半径；None 时从 config 读（运行时）。
    det_cfg: 靶标 detection 参数 dict；None 时用内置默认。
    返回 dict(ok, centers(4,3), threshold_info, candidates, reason)。
    """
    import config as CFG

    cfg = dict(otsu_bins=128, foreground_low_q=0.15, relative_high_w=0.55,
               min_intensity_points=20, voxel_leaf=0.05, cluster_tolerance=0.08,
               min_cluster_points=30, huber_delta=0.02, irls_iterations=20,
               radius_tolerance=0.05, fit_error_max=0.03)
    if det_cfg:
        cfg.update({k: v for k, v in det_cfg.items() if k in cfg})

    dw = getattr(CFG, "DELTA_WIDTH_CIRC", 0.5) if dw is None else dw
    dh = getattr(CFG, "DELTA_HEIGHT_CIRC", 0.39) if dh is None else dh
    radius = getattr(CFG, "CIRCLE_RADIUS", 0.12) if radius is None else radius

    a = np.asarray(cloud, float)
    if a.ndim != 2 or a.shape[1] < 4:
        return dict(ok=False, reason="cloud 必须是 (N,>=4) [x,y,z,intensity]")
    p, it = a[:, :3], a[:, 3]
    if roi is not None:
        x0, x1, y0, y1, z0, z1 = [float(x) for x in roi]
        m = ((p[:, 0] >= x0) & (p[:, 0] <= x1) & (p[:, 1] >= y0) &
             (p[:, 1] <= y1) & (p[:, 2] >= z0) & (p[:, 2] <= z1))
        p, it = p[m], it[m]

    th, info = high_intensity_threshold(
        it, bins=cfg["otsu_bins"], foreground_q=cfg["foreground_low_q"],
        relative_high_w=cfg["relative_high_w"],
        min_points=cfg["min_intensity_points"])
    if th is None:
        return dict(ok=False, reason=info["reason"], threshold_info=info)

    # 体素保留最高强度 → 阈值筛选 → 聚类
    vp, vi = voxel_max_intensity(p, it, cfg["voxel_leaf"])
    hi = vi >= th
    clusters = cluster_points(vp[hi], cfg["cluster_tolerance"],
                              cfg["min_cluster_points"])
    if verbose:
        print(f"  [ring] th={th:.1f} hi_pts={int(hi.sum())} clusters={len(clusters)}")

    cands = []
    for cl in clusters:
        # 用原始高强度点做拟合（体素点已保留原始坐标）
        fit = fit_circle_irls(cl[:, :2], huber_delta=cfg["huber_delta"],
                              n_iter=cfg["irls_iterations"])
        if fit is None:
            continue
        cx, cy, r, rms = fit
        if abs(r - radius) > cfg["radius_tolerance"] or rms > cfg["fit_error_max"]:
            continue
        z = float(np.median(cl[:, 2]))
        cands.append(dict(cx=cx, cy=cy, cz=z, r=r, rms=rms, n=len(cl)))

    if len(cands) < 4:
        return dict(ok=False,
                    reason=f"有效圆环候选不足: {len(cands)} < 4",
                    threshold_info=info, candidates=cands)
    # 半径接近度 + 拟合残差排序，取前 4 个再做矩形几何校验
    cands.sort(key=lambda c: (abs(c["r"] - radius), c["rms"]))
    top = cands[:4]
    rect_err = _rectangle_err([(c["cx"], c["cy"]) for c in top], dw, dh)
    if rect_err > max(dw, dh) * 0.3:
        return dict(ok=False,
                    reason=f"圆环几何不符 0.5×0.4m 矩形: err={rect_err:.3f}m",
                    threshold_info=info, candidates=cands, rect_err=rect_err)
    centers = np.array([[c["cx"], c["cy"], c["cz"]] for c in top], float)
    return dict(ok=True, centers=centers, threshold_info=info,
                candidates=cands, rect_err=float(rect_err))
