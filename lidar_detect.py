"""雷达侧：平面拟合 -> 边界点 -> RANSAC 圆 -> 矩形约束 -> 4 个孔心（雷达系）。

适配「白板 + 4 个镂空圆孔」标定板：孔在点云中表现为点云边界的圆弧，
而非 fast-calib2 分支期望的高反射圆环。
"""
import itertools

import numpy as np
from scipy import spatial

import config as CFG


def _resolve(name, value):
    """None 表示未显式指定，运行时从 config 读取（GUI 改配置后立即生效）。"""
    return getattr(CFG, name) if value is None else value


def fit_plane(pts):
    """两次 SVD 迭代拟合平面，返回中心、法向、内点。"""
    for _ in range(2):
        c = pts.mean(0)
        _, _, vh = np.linalg.svd(pts - c, full_matrices=False)
        n = vh[-1]
        if n[2] < 0:
            n = -n
        pts = pts[np.abs((pts - c) @ n) < 0.012]
    return c, n, pts


def rot_n_to_z(n):
    """把法向 n 旋转到 +z 的旋转矩阵。"""
    z = np.array([0.0, 0.0, 1.0])
    n = n / np.linalg.norm(n)
    v = np.cross(n, z)
    s = np.linalg.norm(v)
    c = np.dot(n, z)
    if s < 1e-9:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * ((1 - c) / (s * s))


def voxel_closest2d(xy, leaf):
    """2D 体素降采样，每个体素保留一点。"""
    keys = np.floor(xy / leaf).astype(np.int64)
    uniq, inv = np.unique(keys, axis=0, return_inverse=True)
    cnt = np.zeros(len(uniq))
    np.add.at(cnt, inv, 1)
    keep = np.zeros(len(xy), bool)
    seen = np.zeros(len(uniq), bool)
    for i in np.argsort(cnt[inv]):
        k = inv[i]
        if not seen[k]:
            seen[k] = True
            keep[i] = True
    return xy[keep]


def boundary_mask(xy, radius=0.035, gap_thresh=np.pi / 4, min_nb=5):
    """邻域角度存在间隙 -> 点云边界点（含孔边界与板外轮廓）。"""
    tree = spatial.cKDTree(xy)
    nbrs = tree.query_ball_point(xy, radius)
    mask = np.zeros(len(xy), bool)
    for i, nb in enumerate(nbrs):
        if len(nb) < min_nb:
            continue
        ang = np.sort(np.arctan2(xy[nb, 1] - xy[i, 1], xy[nb, 0] - xy[i, 0]))
        gaps = np.diff(np.concatenate([ang, [ang[0] + 2 * np.pi]]))
        mask[i] = gaps.max() > gap_thresh
    return mask


def circle_from3(t):
    (x1, y1), (x2, y2), (x3, y3) = t
    a1, b1, c1 = 2 * (x2 - x1), 2 * (y2 - y1), x2**2 + y2**2 - x1**2 - y1**2
    a2, b2, c2 = 2 * (x3 - x1), 2 * (y3 - y1), x3**2 + y3**2 - x1**2 - y1**2
    det = a1 * b2 - a2 * b1
    if abs(det) < 1e-9:
        return None
    cx, cy = (c1 * b2 - c2 * b1) / det, (a1 * c2 - a2 * c1) / det
    return cx, cy, np.hypot(x1 - cx, y1 - cy)


def ransac_circles(P, r_target=None, r_tol=0.035, n_iter=6000,
                   seed=1, inlier_th=0.010, min_inliers=30):
    """在边界点上做半径受限的 RANSAC，逐个剔除内点寻找多个圆。"""
    r_target = _resolve("CIRCLE_RADIUS", r_target)
    P = np.asarray(P, float)[:, :2]  # 只取 x-y；允许调用方传带 z 的点
    rng = np.random.default_rng(seed)
    remaining = np.arange(len(P))
    out = []
    for _ in range(8):
        if len(remaining) < 20:
            break
        Pp = P[remaining]
        best = None
        for _ in range(n_iter):
            res = circle_from3(Pp[rng.choice(len(Pp), 3, replace=False)])
            if res is None:
                continue
            cx, cy, r = res
            if abs(r - r_target) > r_tol:
                continue
            inl = np.abs(np.hypot(Pp[:, 0] - cx, Pp[:, 1] - cy) - r) < inlier_th
            ni = int(inl.sum())
            if best is None or ni > best[0]:
                best = (ni, cx, cy, r, inl)
        if best is None or best[0] < min_inliers:
            break
        ni, cx, cy, r, inl = best
        out.append((cx, cy, r, ni))
        remaining = remaining[~inl]
    return np.array(out)


def find_rectangle(circ, dw=None, dh=None, len_tol=0.06):
    """从检测圆中选出构成 dw×dh 矩形的 4 个，按 6 条两两距离评分。"""
    dw = _resolve("DELTA_WIDTH_CIRC", dw)
    dh = _resolve("DELTA_HEIGHT_CIRC", dh)
    C = circ[:, :2]
    target = np.sort([dh, dh, dw, dw, np.hypot(dw, dh), np.hypot(dw, dh)])
    best, be = None, np.inf
    for comb in itertools.combinations(range(len(C)), 4):
        pts = C[list(comb)]
        d = np.sort([np.linalg.norm(pts[i] - pts[j])
                     for i in range(4) for j in range(i + 1, 4)])
        e = np.max(np.abs(d - target))
        if e < be:
            be, best = e, (pts.copy(), comb)
    return best, be


def cross2(a, b):
    return a[0] * b[1] - a[1] * b[0]


def sort_ccw(pts):
    c = pts.mean(0)
    v = pts[np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))]
    if cross2(v[1] - v[0], v[2] - v[1]) > 0:
        v[[1, 3]] = v[[3, 1]]
    return v


def detect(cloud, roi, dw=None, dh=None, radius=None,
           verbose=False, plane_hint=None):
    """cloud 可为 npy 路径或 (N,>=3) 数组；roi=(xmin,xmax,ymin,ymax,zmin,zmax)。

    plane_hint=(中心3, 法向3)：可选，由 auto_config 从密度峰值算出的精确板面。
    提供时跳过内部 fit_plane（ROI 边缘背景会把内部拟合带偏），只按该平面取内点。
    """
    dw = _resolve("DELTA_WIDTH_CIRC", dw)
    dh = _resolve("DELTA_HEIGHT_CIRC", dh)
    radius = _resolve("CIRCLE_RADIUS", radius)
    a = np.load(cloud) if isinstance(cloud, str) else cloud
    x, y, z = a[:, 0], a[:, 1], a[:, 2]
    xmin, xmax, ymin, ymax, zmin, zmax = roi
    m = (x >= xmin) & (x <= xmax) & (y >= ymin) & (y <= ymax) & (z >= zmin) & (z <= zmax)
    if m.sum() < 100:
        return dict(ok=False, reason="ROI too small")
    if plane_hint is not None:
        pc, pn = np.asarray(plane_hint[0], float), np.asarray(plane_hint[1], float)
        if pn[0] < 0:
            pn = -pn
        region = a[m][:, :3].astype(float)
        dd = np.abs((region - pc) @ pn)
        plane = region[dd < 0.012]
        if len(plane) < 200:
            plane = region[dd < 0.025]
        c, n = pc, pn
    else:
        c, n, plane = fit_plane(a[m][:, :3].astype(float))
    R = rot_n_to_z(n)
    al = (R @ plane.T).T
    xy = voxel_closest2d(al[:, :2], 0.006)
    P = xy[boundary_mask(xy)]
    z0 = al[:, 2].mean()
    if verbose:
        print(f"  plane n={n.round(3)} inliers={len(plane)} boundary={len(P)}")

    circ = ransac_circles(P, r_target=radius, seed=1)
    if len(circ) < 4:
        return dict(ok=False, reason=f"only {len(circ)} circles")
    best, be = find_rectangle(circ, dw, dh)
    if best is None or be > 0.08:
        return dict(ok=False, reason=f"rectangle err {be:.3f}", circ=circ)
    centers2d = best[0].copy()
    if verbose:
        print(f"  rectangle err={be * 1000:.1f} mm")

    # 用每个圆附近的薄环点做代数圆拟合，联合精修圆心
    K = len(centers2d)
    centers = centers2d.copy()
    ring_lo, ring_hi = radius - 0.018, radius + 0.03
    for _ in range(12):
        dist = np.linalg.norm(xy[:, None, :] - centers[None, :, :], axis=2)
        new = centers.copy()
        for k in range(K):
            sel = (dist[:, k] >= ring_lo) & (dist[:, k] <= ring_hi)
            if sel.sum() <= 15:
                continue
            q = xy[sel]
            A = np.column_stack([2 * q[:, 0], 2 * q[:, 1], np.ones(len(q))])
            sol, *_ = np.linalg.lstsq(A, q[:, 0] ** 2 + q[:, 1] ** 2, rcond=None)
            cx, cy, cc = sol
            rr = np.sqrt(max(cc + cx * cx + cy * cy, 0))
            if abs(rr - radius) < 0.03:
                new[k] = [cx, cy]
        if np.max(np.linalg.norm(new - centers, axis=1)) < 1e-4:
            break
        centers = new

    centers_al = np.column_stack([centers, np.full(4, z0)])
    centers_lidar = (R.T @ centers_al.T).T
    # 与上游一致的 CCW 排序（经过伪相机坐标）
    cam = np.column_stack([-centers_lidar[:, 1], -centers_lidar[:, 2], centers_lidar[:, 0]])
    cam_s = sort_ccw(cam)
    centers_lidar = np.column_stack([cam_s[:, 2], -cam_s[:, 0], -cam_s[:, 1]])
    if verbose:
        d = np.sort([np.linalg.norm(centers[i] - centers[j])
                     for i in range(4) for j in range(i + 1, 4)])
        print(f"  2D centers: {centers.round(4).tolist()}")
        print(f"  pair dist:  {d.round(4)} (target "
              f"{np.sort([dh, dh, dw, dw, np.hypot(dw, dh), np.hypot(dw, dh)]).round(3)})")
    return dict(ok=True, centers=centers_lidar, centers2d=centers,
                R=R, n=n, c=c, z0=z0, circ=circ)


if __name__ == "__main__":
    np.set_printoptions(suppress=True, precision=4)
    for bag in CFG.BAGS:
        print("=====", bag, "=====")
        r = detect(f"{CFG.DATA_DIR}/{bag}_cloud.npy", CFG.ROI_DB[bag], verbose=True)
        print("  OK:", r["ok"], r.get("reason", ""))
