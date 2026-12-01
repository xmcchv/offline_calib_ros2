# -*- coding: utf-8 -*-
"""3D 场景数据构建：投影取色、z-buffer、后染色剔除与辅助几何线段。"""
import base64
import os

import cv2
import numpy as np
from scipy.ndimage import minimum_filter

import config as CFG
from calibrate import image_for
from validate import load_result, project

from .state import (
    USE_ZBUFFER,
    ZBUF_DROP_MODE,
    USE_BOARD_FILTER,
    USE_ROI_CROP,
    DEFAULT_MAX_POINTS,
    RGB_OUTSIDE_COLOR,
    BOARD_PLANE_TH,
    BOARD_MARGIN,
    RGB_HIDDEN_COLOR,
    USE_INTENSITY_FILTER,
    INTENSITY_MIN_DEFAULT,
    USE_BEHIND_CLEANUP,
    BEHIND_OCCLUDER_MAX_POINTS,
    BEHIND_RADIUS_PX,
    BEHIND_MIN_GAP,
    BEHIND_COLOR_TOL,
    BEHIND_PLANE_RESID,
    BEHIND_EXTENT_M,
    BEHIND_MIN_SAMPLES,
    BEHIND_SAME_SURFACE_R,
    BEHIND_MIN_OCC_RATIO,
    BEHIND_MAX_GAP_M,
)

# 3D 可视化的标定结果缓存：按 calibration.json 的 mtime 自动失效，
# 这样 GUI 里重新标定后无需重启服务，3D 视图会拿到新外参。
_RESULT3D = None
_RESULT3D_MTIME = 0

# ====================================================================
# 浏览器交互式 3D 可视化（已合并自 view3d_server.py，共用本服务端口）
# 前端页面 web_3d/index.html 通过 iframe 内嵌；所有请求走同源相对路径。
# 数据用 little-endian float32 + base64 传输，体积比 JSON 小很多。
# ====================================================================
def _result3d():
    global _RESULT3D, _RESULT3D_MTIME
    path = CFG.CALIB_JSON
    mtime = os.path.getmtime(path) if os.path.exists(path) else 0
    if _RESULT3D is None or mtime != _RESULT3D_MTIME:
        _RESULT3D = load_result()
        _RESULT3D_MTIME = mtime
    return _RESULT3D


def b64(a):
    """numpy 数组 -> base64(float32 little-endian)，前端用 Float32Array 还原。"""
    a = np.ascontiguousarray(np.asarray(a, dtype="<f4"))
    return base64.b64encode(a.tobytes()).decode("ascii")


def b64_i32(a):
    """numpy 数组 -> base64(int32 little-endian)，用于深度链索引。"""
    a = np.ascontiguousarray(np.asarray(a, dtype="<i4"))
    return base64.b64encode(a.tobytes()).decode("ascii")


def _z_chain(pix, z, n, idx):
    """同像素按深度近->远建链，返回 (链首标记, 次近点索引, n_heads, n_occluded)。

    idx 是候选点在整包显示数组中的全局下标（候选点往往不连续），
    返回的 head/nxt 都按全局下标寻址，前端才能直接沿链回溯。
    前端拿到 zhead/znext 后可在滑杆变化时回溯：链首强度不够就沿 znext 找次近，
    不必重新请求后端。后端只负责把每个候选点的「自身像素颜色」和深度链给前端。
    """
    head = np.zeros(n, np.uint8)
    nxt = np.full(n, -1, np.int32)
    if not len(pix):
        return head, nxt, 0, 0
    gi = np.asarray(idx, np.int32)
    p = np.asarray(pix, np.int64)
    order = np.lexsort((np.asarray(z, float), p))
    po = p[order]
    first = np.r_[True, po[1:] != po[:-1]]
    head[gi[order[first]]] = 1
    later = np.flatnonzero(~first)
    if len(later):
        nxt[gi[order[later - 1]]] = gi[order[later]]
    return head, nxt, int(first.sum()), int(len(later))


def intensity_colors(inten):
    t = np.clip((np.asarray(inten, float) - 40.0) / 100.0, 0, 1)
    return np.column_stack([t, 1.0 - t, np.full_like(t, 0.35)])


def _frustum_segments(T, K, z_near=0.25, z_far=3.5):
    """返回视锥 12 条边的线段端点 (24,3)，已变换到雷达系。"""
    Tlc = np.linalg.inv(np.asarray(T, float))
    fx, fy = K[0][0], K[1][1]
    cx, cy = K[0][2], K[1][2]
    w, h = CFG.IMAGE_WIDTH, CFG.IMAGE_HEIGHT

    def corners(z):
        return np.array([
            [(0 - cx) / fx * z, (0 - cy) / fy * z, z],
            [(w - cx) / fx * z, (0 - cy) / fy * z, z],
            [(w - cx) / fx * z, (h - cy) / fy * z, z],
            [(0 - cx) / fx * z, (h - cy) / fy * z, z],
        ])

    pts = np.vstack([corners(z_near), corners(z_far)])
    pts_l = (Tlc @ np.hstack([pts, np.ones((8, 1))]).T).T[:, :3]
    edges = [(0, 1), (1, 2), (2, 3), (3, 0),
             (4, 5), (5, 6), (6, 7), (7, 4),
             (0, 4), (1, 5), (2, 6), (3, 7)]
    seg = np.array([pts_l[i] for e in edges for i in e], float)
    return seg, pts_l


def _ring_segments(lidar_centers, radius=0.115, nseg=48):
    c = np.asarray(lidar_centers, float)
    e1, e2 = c[1] - c[0], c[3] - c[0]
    n = np.cross(e1, e2); n /= np.linalg.norm(n)
    ref = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(n, ref)) > 0.9:
        ref = np.array([1.0, 0.0, 0.0])
    u = np.cross(n, ref); u /= np.linalg.norm(u)
    v = np.cross(n, u)
    seg = []
    for center in c:
        ang = np.linspace(0, 2 * np.pi, nseg, endpoint=False)
        ring = center + radius * (np.cos(ang)[:, None] * u + np.sin(ang)[:, None] * v)
        for i in range(nseg):
            seg += [ring[i], ring[(i + 1) % nseg]]
    return np.array(seg, float)


def _board_outline_segments(lidar_centers, half_w=None, half_h=None):
    """用 4 个雷达圆孔中心拟合板面，画出标定板矩形轮廓（线段数组，雷达系）。

    雷达侧圆心经 sort_ccw 排序，与相机侧 board_geometry 的编号顺序不同：
    c0→c1≈0.39m(板高 dh)、c0→c3≈0.50m(板宽 dw)。不能固定用 c[1]-c[0] 当板宽，
    否则矩形转 90°、套不住白板。

    做法：从 c[0] 的两条邻边里，按【实际边长】区分宽/高——较长的边(≈dw)作为
    板宽轴 u 配 half_w，较短的边(≈dh)作为板高轴 v 配 half_h。这样不依赖圆心编号
    顺序，对任意排序都成立。尺寸取白板物理外边界的半尺寸（人工测量填入，见
    config.BOARD_HALF_W/H）：半宽 0.70m、半高 0.52m，比 marker 印刷区
    (0.63/0.43)大一圈，正好套住白板。可在 config.py 或 GUI 阶段②调整。
    该尺寸仅用于画轮廓，不参与外参求解。

    返回 (8,3) 线段端点，4 条边，每条边 2 个点。
    """
    if half_w is None:
        half_w = CFG.BOARD_HALF_W
    if half_h is None:
        half_h = CFG.BOARD_HALF_H
    c4 = np.asarray(lidar_centers, float)
    c = c4.mean(0)
    # c[0] 与另外三点中最近的兩個即为两条邻边；按 length 判断哪条是宽、哪条是高
    dists = [np.linalg.norm(c4[i] - c4[0]) for i in (1, 2, 3)]
    near = sorted(range(1, 4), key=lambda i: dists[i - 1])[:2]
    e_a, e_b = c4[near[0]] - c4[0], c4[near[1]] - c4[0]
    la, lb = np.linalg.norm(e_a), np.linalg.norm(e_b)
    e_wide, e_high = (e_a, e_b) if la >= lb else (e_b, e_a)   # 长边=板宽
    u = e_wide / np.linalg.norm(e_wide)
    n = np.cross(e_wide, e_high)
    n /= np.linalg.norm(n)
    v = np.cross(n, u)
    corners = np.array([
        c - half_w * u - half_h * v,
        c + half_w * u - half_h * v,
        c + half_w * u + half_h * v,
        c - half_w * u + half_h * v,
    ])
    edges = [(0, 1), (1, 2), (2, 3), (3, 0)]
    return np.array([corners[i] for e in edges for i in e], float)


def _axis_segments(origin, R=None, length=0.3):
    """原点出发的 xyz 三轴线段 (6,3)，R 为 3x3 旋转（相机系用）。"""
    o = np.asarray(origin, float)
    if R is None:
        R = np.eye(3)
    dirs = np.asarray(R, float) @ np.eye(3)
    seg = np.vstack([o, o + dirs[0] * length,
                     o, o + dirs[1] * length,
                     o, o + dirs[2] * length])
    return seg


def board_point_mask(pts, lidar_centers, plane_th=None, margin=None):
    """用 4 个雷达圆心拟合板面平面，返回'点在板面上'的布尔 mask。

    板面是一个平面矩形：用圆心做 SVD 得到法向 n 与面内两主轴 u,v，
    保留 |点到平面距离| < plane_th 且落在圆心矩形(+margin 余量)内的点。
    对任意场景通用，不依赖手调 ROI。
    """
    plane_th = BOARD_PLANE_TH if plane_th is None else plane_th
    margin = BOARD_MARGIN if margin is None else margin
    c4 = np.asarray(lidar_centers, float)
    c = c4.mean(0)
    _, _, Vt = np.linalg.svd(c4 - c)
    n, u, v = Vt[-1], Vt[0], Vt[1]
    lu, lv = (c4 - c) @ u, (c4 - c) @ v
    d = (pts - c) @ n
    pu, pv = (pts - c) @ u, (pts - c) @ v
    return ((np.abs(d) < plane_th) &
            (pu >= lu.min() - margin) & (pu <= lu.max() + margin) &
            (pv >= lv.min() - margin) & (pv <= lv.max() + margin))


def generic_behind_cleanup(cloud_all, pts, u, v, zc, img, colorable, T, K, D,
                           du=0.0, dv=0.0, zmap_override=None, zfront_override=None):
    """通用「物体后染色点」剔除：返回 (全局 bool mask, 统计)。

    不依赖标定板平面/白色像素/ROI。判据四条件同时成立：
      1. 邻域内存在明显更近的深度样本（z 差 > BEHIND_MIN_GAP）；
      2. 这些近点能拟合成一块相干的局部表面片（平面残差 < BEHIND_PLANE_RESID）；
      3. 相机到当前点的射线与该表面片相交，且交点落在表面片覆盖范围内；
      4. 当前点像素颜色与前景表面颜色一致（说明它确实被该前景物体染色）。

    zmap_override / zfront_override：sync 模式下用【全部帧点云】预先建好的深度图，
    否则单帧点云可能没扫到遮挡物，导致背景点漏检（前景色被赋给背景点）。
    """
    stats = dict(n_candidates=0, n_depth_pixels=0, n_removed=0)
    mask = np.zeros(len(pts), bool)
    if not USE_BEHIND_CLEANUP or not colorable.any():
        return mask, stats

    H, W = img.shape[:2]
    if zmap_override is None:
        # 用全量点云（或大样本）建立逐像素最小深度图：前景物体可能很稀疏，
        # 只用渲染抽样点会漏掉遮挡物。
        n_all = len(cloud_all)
        if BEHIND_OCCLUDER_MAX_POINTS and n_all > BEHIND_OCCLUDER_MAX_POINTS:
            oi = np.linspace(0, n_all - 1, BEHIND_OCCLUDER_MAX_POINTS).astype(int)
        else:
            oi = np.arange(n_all)
        uo, vo, zo = project(np.asarray(cloud_all[oi, :3], float), T, K, D)
        if du or dv:
            uo, vo = uo + float(du), vo + float(dv)
        inb_o = (np.isfinite(uo) & np.isfinite(vo) & np.isfinite(zo) &
                 (zo > 1e-6) & (uo >= 0) & (uo < W) & (vo >= 0) & (vo < H))
        pix_o = (vo[inb_o].astype(int) * W + uo[inb_o].astype(int)).astype(np.int64)
        zo_f = zo[inb_o].astype(np.float32)
        order = np.lexsort((zo_f, pix_o))
        ps = pix_o[order]
        first = np.r_[True, ps[1:] != ps[:-1]]
        zmap = np.full(H * W, np.inf, np.float32)
        zmap[ps[order[first]]] = zo_f[order[first]]
        zmap = zmap.reshape(H, W)
        stats["n_depth_pixels"] = int(first.sum())
    else:
        zmap = zmap_override
        stats["n_depth_pixels"] = int(np.isfinite(zmap).sum())

    # 邻域最近深度：判断"附近是否有更近的表面"
    if zfront_override is not None:
        zfront = zfront_override
    else:
        ksz = 2 * BEHIND_RADIUS_PX + 1
        zfront = minimum_filter(zmap, size=ksz, mode="constant", cval=np.inf)

    ci = np.flatnonzero(colorable)
    ui = np.clip(u[ci].astype(int), 0, W - 1)
    vi = np.clip(v[ci].astype(int), 0, H - 1)
    zi = zc[ci]
    zf = zfront[vi, ui]
    cand = np.isfinite(zf) & (zi > zf + BEHIND_MIN_GAP)
    ci, ui, vi, zi = ci[cand], ui[cand], vi[cand], zi[cand]
    stats["n_candidates"] = int(len(ci))
    if not len(ci):
        return mask, stats

    fx, fy, cx, cy = K[0][0], K[1][1], K[0][2], K[1][2]
    R = BEHIND_RADIUS_PX
    removed = np.zeros(len(ci), bool)
    for k, (upx, vpx, zp) in enumerate(zip(ui, vi, zi)):
        x0, x1 = max(0, upx - R), min(W, upx + R + 1)
        y0, y1 = max(0, vpx - R), min(H, vpx + R + 1)
        sub = zmap[y0:y1, x0:x1]
        ys, xs = np.nonzero(np.isfinite(sub))
        zs = sub[ys, xs]
        sel = ((zs < zp - BEHIND_MIN_GAP) &
               (zs >= max(BEHIND_MIN_OCC_RATIO * zp, zp - BEHIND_MAX_GAP_M)))
        if int(sel.sum()) < BEHIND_MIN_SAMPLES:
            continue
        xs, ys, zs = xs[sel] + x0, ys[sel] + y0, zs[sel]

        # 颜色一致性：被前景染色 => 当前像素与该前景表面像素颜色接近
        cpix = img[vpx, upx]
        csel = np.linalg.norm(img[ys, xs] - cpix, axis=1) < BEHIND_COLOR_TOL
        if int(csel.sum()) < BEHIND_MIN_SAMPLES:
            continue
        xs, ys, zs = xs[csel], ys[csel], zs[csel]

        # 用近点相机系 3D 坐标拟合局部表面片（平面在图像上对应 1/z 线性，
        # 但小邻域内直接用 3D 点 SVD 更稳健，也避免畸变残余放大误差）
        Q = np.column_stack([(xs - cx) * zs / fx, (ys - cy) * zs / fy, zs])
        P = np.array([(upx - cx) * zp / fx, (vpx - cy) * zp / fy, zp])
        if np.min(np.linalg.norm(Q - P, axis=1)) < BEHIND_SAME_SURFACE_R:
            continue                       # 同表面保护：斜面上的近邻不算遮挡
        ctr = Q.mean(0)
        X = Q - ctr
        _, _, Vt = np.linalg.svd(X, full_matrices=False)
        nv = Vt[-1]
        if np.median(np.abs(X @ nv)) > BEHIND_PLANE_RESID:
            continue

        ray = np.array([(upx - cx) * zp / fx, (vpx - cy) * zp / fy, zp])
        denom = float(ray @ nv)
        if abs(denom) < 1e-9:
            continue
        s = float((ctr @ nv) / denom)
        if not (0.0 < s < 1.0):        # 交点必须在相机与当前点之间
            continue
        hp = s * ray - ctr
        e1, e2 = Vt[0], Vt[1]
        p1, p2 = X @ e1, X @ e2
        h1, h2 = hp @ e1, hp @ e2
        # 交点必须落在表面片实际覆盖范围内，禁止拿小块表面外推遮挡整幅图
        if (h1 < p1.min() - BEHIND_EXTENT_M or h1 > p1.max() + BEHIND_EXTENT_M or
                h2 < p2.min() - BEHIND_EXTENT_M or h2 > p2.max() + BEHIND_EXTENT_M):
            continue
        removed[k] = True

    mask[ci[removed]] = True
    stats["n_removed"] = int(removed.sum())
    return mask, stats


def _frames_path(bag):
    return f"{CFG.DATA_DIR}/{bag}_frames.npz"


def build_scene_sync(d, T, K, D, max_points, du, dv, delay=0.0):
    """帧同步彩色点云：逐帧用各自配对图像取色，然后【全局一次 z-buffer】再合并。

    关键设计（2026-11-18 修正）：z-buffer 必须在全部帧的点汇集后只做一次，
    而不是逐帧各做一次。原因：单帧点云稀疏（二维码每个像素区中位仅 ~6 点），
    逐帧 z-buffer 每帧只留这 6 点里最近的一个，机扫抖动使最近点常落在方块边缘
    或透孔背景，黑方块被涂白，二维码对比度仅 0.009；全局 z-buffer 让所有帧的点
    一起竞争，静止的板表面点稳定胜出，对比度提升到 0.090（优于累计+单图的 0.073），
    同时每个点仍取自它【配对帧】的图像，保持时间对应关系。

    d 为 <bag>_frames.npz 的 np.load 结果，含：
      pts(N,5) / offsets(F+1) / img_idx(F) / imgs(M,H,W,3)
    delay: 只叠加最后 delay 秒内的配对帧（0 = 全部）。用于手动控制叠加时长。
    返回 (payload 数据子集, 统计 dict)。
    """
    pts_all = d["pts"]
    offsets = d["offsets"]
    img_idx = d["img_idx"]
    imgs_u8 = d["imgs"]                 # (M,H,W,3) uint8 RGB
    pc_t = d["pc_t"]                    # 每帧 bag 接收时间(ns)，用于 delay 窗口
    n_frames_all = len(offsets) - 1
    M, H, W = imgs_u8.shape[:3]

    # ---- delay 时间窗口：取最后 delay 秒的帧（以最后一帧时间为终点）----
    if delay and delay > 0 and n_frames_all:
        t_cut = int(pc_t[-1]) - int(round(float(delay) * 1e9))
        use_frames = np.flatnonzero(pc_t >= t_cut)
        if not len(use_frames):
            use_frames = np.array([n_frames_all - 1], int)
    else:
        use_frames = np.arange(n_frames_all)
    n_frames = int(len(use_frames))
    # 参与叠加的点区间（use_frames 在时间上连续）
    s0 = int(offsets[use_frames[0]])
    e0 = int(offsets[use_frames[-1] + 1])
    n_total = e0 - s0
    span_s = float((pc_t[-1] - pc_t[0]) / 1e9) if n_frames_all > 1 else 0.0
    used_span_s = float((pc_t[use_frames[-1]] - pc_t[use_frames[0]]) / 1e9) if n_frames > 1 else 0.0

    drop = np.asarray(RGB_HIDDEN_COLOR if ZBUF_DROP_MODE == 'hide'
                      else RGB_OUTSIDE_COLOR, float)
    # 每个点用它配对帧的图像取色（全局缓冲，避免逐帧 z-buffer）
    # 注意：数组必须按【全量点】分配，因为 offsets 是全量帧索引；
    # n_total 只表示本次 delay 窗口实际参与叠加的点数（用于抽样与统计）。
    n_alloc = int(len(pts_all))
    col_all = np.tile(drop, (n_alloc, 1))
    valid_all = np.zeros(n_alloc, np.uint8)     # 1 = 视场内、拿到真实图像 RGB
    pix_all = np.full(n_alloc, -1, np.int32)
    z_all = np.full(n_alloc, np.inf, np.float64)
    u_all = np.full(n_alloc, np.inf, np.float64)   # 供后染色剔除复用，避免二次投影
    v_all = np.full(n_alloc, np.inf, np.float64)

    # ---- 逐帧：投影 + 从配对图像取色（不做深度测试）----
    for i in use_frames:
        s, e = int(offsets[i]), int(offsets[i + 1])
        if e <= s:
            continue
        pts_f = pts_all[s:e, :3].astype(np.float64)
        img = imgs_u8[int(img_idx[i])].astype(np.float64) / 255.0

        u, v, zc = project(pts_f, T, K, D)
        if du or dv:
            u, v = u + float(du), v + float(dv)
        inb = (np.isfinite(u) & np.isfinite(v) & np.isfinite(zc) & (zc > 1e-6) &
               (u >= 0) & (u < W) & (v >= 0) & (v < H))
        if not inb.any():
            continue
        gi = np.arange(s, e)[inb]                      # 全局点索引
        uu = np.clip(u[inb].astype(int), 0, W - 1)
        vv = np.clip(v[inb].astype(int), 0, H - 1)
        pix_all[gi] = vv * W + uu
        z_all[gi] = zc[inb]
        u_all[gi], v_all[gi] = u[inb], v[inb]
        col_all[gi] = img[vv, uu]
        valid_all[gi] = 1

    # ---- 全局深度排序：所有帧的点一起竞争，同像素按相机系 z 近->远 ----
    # 低强度过滤改到前端 z-buffer 之后做：这里不再把远点直接判成"无颜色"，
    # 而是把每像素的候选点按深度连成链发给前端。滑杆调阈值时前端沿链回溯，
    # 让次近的有效点补上，不会在板边毛边被滤掉后留下空洞。
    val_idx = np.flatnonzero(valid_all)
    n_occluded = 0
    if len(val_idx):
        z_v = z_all[val_idx]
        p_v = pix_all[val_idx]
        order = np.lexsort((z_v, p_v))                  # 同像素按深度近->远
        ps = p_v[order]
        first = np.r_[True, ps[1:] != ps[:-1]]          # 每像素第一个 = 全局最近
        n_occluded = len(val_idx) - int(first.sum())
        surv = val_idx[order[first]]                    # 仅用于后染色剔除的代表点
    else:
        surv = np.empty(0, int)

    # ---- 全局深度图：用【所有帧】的点建立，单帧点云可能没扫到遮挡物 ----
    # 相机/雷达视角不一致时，背景点投影到前景物体像素上会取到前景色；
    # 只用单帧建深度图会漏检，必须用跨帧累积的最近表面作判据。
    zmap2d = np.full((H, W), np.inf, np.float32)
    zfront = zmap2d
    n_behind_depth_pixels = 0
    if USE_BEHIND_CLEANUP and len(val_idx):
        vi = np.clip(v_all[val_idx].astype(int), 0, H - 1)
        ui = np.clip(u_all[val_idx].astype(int), 0, W - 1)
        pix_o = (vi * W + ui).astype(np.int64)
        zo_f = z_all[val_idx].astype(np.float32)
        order = np.lexsort((zo_f, pix_o))
        ps = pix_o[order]
        first = np.r_[True, ps[1:] != ps[:-1]]
        zmap2d.reshape(-1)[ps[order[first]]] = zo_f[order[first]]
        ksz = 2 * BEHIND_RADIUS_PX + 1
        zfront = minimum_filter(zmap2d, size=ksz, mode="constant", cval=np.inf)
        n_behind_depth_pixels = int(first.sum())

    # ---- 通用后染色剔除（sync 模式此前漏做，前景色被赋给背景点）----
    # 只对每像素最近的代表点做，数量小很多；颜色一致性用各自配对帧图像。
    n_behind = 0
    n_behind_cand = 0
    if USE_BEHIND_CLEANUP:
        if len(surv):
            frame_of = np.searchsorted(offsets, surv, side="right") - 1
            for i in np.unique(frame_of):
                gi = surv[frame_of == i]
                if not len(gi):
                    continue
                img = imgs_u8[int(img_idx[i])].astype(np.float64) / 255.0
                bm, st = generic_behind_cleanup(
                    pts_all, pts_all[gi, :3].astype(float),
                    u_all[gi], v_all[gi], z_all[gi], img,
                    np.ones(len(gi), bool), T, K, D, du, dv,
                    zmap_override=zmap2d, zfront_override=zfront)
                bad = gi[bm]
                if len(bad):
                    col_all[bad] = drop     # 被前景染色的背景点：恢复中性灰
                    valid_all[bad] = 0
                n_behind += int(st["n_removed"])
                n_behind_cand += int(st["n_candidates"])
    # ---- 逐像素深度链：候选点各自保留自身像素颜色，供前端按阈值动态回溯 ----
    cand = np.flatnonzero(valid_all)
    zhead_all = np.zeros(n_alloc, np.uint8)
    znext_all = np.full(n_alloc, -1, np.int32)
    if USE_ZBUFFER:
        zhead_all, znext_all, n_rgb, n_occluded = _z_chain(
            pix_all[cand], z_all[cand], n_alloc, cand)
    else:
        zhead_all[cand] = 1
        n_rgb = len(cand)
        n_occluded = 0

    # ---- 抽样用于 WebGL 渲染：有效 RGB 点优先满额 ----
    # 实测：577 万点经全局 z-buffer 后有效彩色点约 28.4 万；旧做法在全量点上
    # 均匀抽 20 万，只命中约 1 万有效点（95% 名额浪费在灰色遮挡点），这正是
    # "逐帧同步点云看起来很稀"的真正原因。现在优先把有效彩色点纳入候选，
    # 名额不够时在有效点内均匀抽；若有效点不足，剩余名额用其他点补齐保留几何全貌。
    pool = np.arange(s0, e0)
    vpool = pool[valid_all[pool] > 0]
    if len(vpool) >= max_points:
        sel = vpool[np.linspace(0, len(vpool) - 1, max_points).astype(int)]
    else:
        rest = pool[valid_all[pool] == 0]
        need = min(max_points - len(vpool), len(rest))
        extra = rest[np.linspace(0, len(rest) - 1, need).astype(int)] if need else np.empty(0, int)
        sel = np.sort(np.concatenate([vpool, extra]))

    # znext 原本指向全量点索引，重映射到本次抽样后的前端点序号
    pos = np.full(n_alloc, -1, np.int32)
    pos[sel] = np.arange(len(sel), dtype=np.int32)
    znext_sel = pos[znext_all[sel]]

    result = dict(
        pts=pts_all[sel],
        col_int=intensity_colors(pts_all[sel, 3]),
        col_rgb=col_all[sel],
        rgb_valid=valid_all[sel],
        zhead=zhead_all[sel],
        znext=znext_sel,
        stats=dict(n_frames=n_frames, n_frames_all=n_frames_all,
                   n_images=M, n_total=n_total,
                   n_rgb=n_rgb, n_occluded=n_occluded,
                   n_behind=n_behind, n_behind_candidates=n_behind_cand,
                   n_behind_depth_pixels=n_behind_depth_pixels,
                   zbuf_scope="global",
                   duration_s=round(span_s, 2), used_s=round(used_span_s, 2),
                   delay_s=round(float(delay or 0.0), 2),
                   pair_dt_median_ms=float(np.median(d["dt_ns"]) / 1e6),
                   pair_dt_max_ms=float(np.max(d["dt_ns"]) / 1e6)),
    )
    return result


def build_scene(bag, max_points=DEFAULT_MAX_POINTS, du=0.0, dv=0.0, color_mode="accum", delay=0.0):
    """构造一个场景的全部 3D 数据（二进制 base64 编码）。

    du, dv: UV_OFFSET 像素微调 (du,dv)，与真机节点 ros2_colorize_cloud.py 语义一致。
            投影后整体平移 uv 再取色，用于验证/补偿系统性投影偏移。

    color_mode 着色方案：
      "accum"（默认）：整包累计点云 + 单帧图像做一次全局 z-buffer。
        板被 330 帧扫过、点密集堆叠，二维码/圆孔特征对比度高（实测约 0.073），
        适合"看清图像特征/哪里是二维码"。
      "sync"：逐帧把稀疏点云映射到各自配对图像上色再合并（无跨帧串色）。
        单帧每像素仅约 6 点，特征对比度低（实测约 0.009），但时间对应最严格。
    若 color_mode="sync" 但无 <bag>_frames.npz，则自动回退到 "accum"。
    delay: 仅 sync 模式生效，只叠加最后 delay 秒的配对帧（0 = 全部）。
    """
    r = _result3d()
    T = np.array(r["T_cam_lidar"], float)
    K = np.array(r["K"], float)
    D = np.array(r.get("D", [0, 0, 0, 0, 0]), float)
    Tlc = np.linalg.inv(T)
    # 相机在雷达系(=前端 Three.js 世界系)的位姿，供"相机视角"一键对齐：
    #   T: 雷达系 -> 相机系(x右/y下/z前)；Tlc: 相机系 -> 雷达系
    #   pos  = 相机原点；fwd = 光轴(相机+z)；up = 图像上方(相机-y)
    cam_pos  = Tlc[:3, 3]
    cam_fwd  = Tlc[:3, :3] @ np.array([0, 0, 1.0])
    cam_upv  = Tlc[:3, :3] @ np.array([0, -1.0, 0])
    cam_target = cam_pos + cam_fwd * 2.2   # 正前方 2.2m(标定板约在此距离)

    sc = next((s for s in r["scenes"] if s["bag"] == bag), None)
    if sc is None:
        raise ValueError(f"unknown bag: {bag}")

    # ---- 点云 + 颜色 ----
    # 优先帧同步：逐帧映射到配对图像上色再合并（无跨帧串色）；
    # 回退：整包累计点云 + 单帧图像（旧行为，供未重新提取的 bag 使用）。
    frame_stats = None
    if color_mode == "sync" and os.path.exists(_frames_path(bag)):
        fd = np.load(_frames_path(bag))
        sync = build_scene_sync(fd, T, K, D, max_points, du, dv, delay)
        pts = sync["pts"][:, :3].astype(float)
        inten = sync["pts"][:, 3]
        col_int = sync["col_int"]
        col_rgb = sync["col_rgb"]
        valid = sync["rgb_valid"]
        zhead = sync["zhead"]
        znext = sync["znext"]
        frame_stats = sync["stats"]
        n_total = frame_stats["n_total"]
        n_rgb = frame_stats["n_rgb"]
        n_occluded = frame_stats["n_occluded"]
        n_behind = frame_stats["n_behind"]
        n_board = 0
        roi = sc.get("roi")
        behind_stats = dict(n_candidates=frame_stats["n_behind_candidates"],
                            n_depth_pixels=frame_stats["n_behind_depth_pixels"])
    else:
        # ---- 点云：默认用全部点云（不做 ROI 裁剪），仅按显示上限均匀抽样 ----
        a = np.load(f"{CFG.DATA_DIR}/{bag}_cloud.npy")
        roi = sc.get("roi")
        if USE_ROI_CROP and roi:
            xmin, xmax, ymin, ymax, zmin, zmax = roi
            m = ((a[:, 0] >= xmin) & (a[:, 0] <= xmax) &
                 (a[:, 1] >= ymin) & (a[:, 1] <= ymax) &
                 (a[:, 2] >= zmin) & (a[:, 2] <= zmax))
            p = a[m]
        else:
            p = a  # 全量：不裁剪 ROI
        n_total = int(len(p))
        if n_total > max_points:
            p = p[np.linspace(0, n_total - 1, max_points).astype(int)]
        pts = p[:, :3].astype(float)
        inten = p[:, 3]

        # ---- 两套颜色 ----
        col_int = intensity_colors(inten)
        img = cv2.cvtColor(cv2.imread(image_for(bag)), cv2.COLOR_BGR2RGB).astype(np.float64) / 255.0
        H, W = img.shape[:2]
        u, v, zc = project(pts, T, K, D)  # 含畸变；zc = 相机系深度（越小越近）
        # UV_OFFSET：像素整体平移 (du,dv)，与真机节点一致（在取色前对所有点生效）
        if du or dv:
            u = u + float(du)
            v = v + float(dv)
        inb = (np.isfinite(u) & np.isfinite(v) & np.isfinite(zc) & (zc > 1e-6) &
               (u >= 0) & (u < W) & (v >= 0) & (v < H))

        # ---- RGB 映射：候选点各自取自身像素 RGB + 逐像素深度链 ----
        # 低强度过滤不再在后端抢占 z-buffer：每个候选点都带自己的颜色和深度序号，
        # 前端按阈值沿链找最近合格点，避免"毛边点被滤掉但后面的点补不上"的空洞。
        board = board_point_mask(pts, sc["lidar"]) if USE_BOARD_FILTER else np.ones(len(pts), bool)
        colorable = inb & board
        n_board = int(board.sum())

        # ---- 通用物体后染色点剔除 ----
        behind_mask, behind_stats = generic_behind_cleanup(
            a, pts, u, v, zc, img, colorable, T, K, D, du, dv)
        n_behind = behind_stats["n_removed"]
        colorable = colorable & ~behind_mask

        # 默认颜色：投影到图像外的点无对应像素，用中性灰（保证全部点云可见）
        drop = RGB_HIDDEN_COLOR if ZBUF_DROP_MODE == 'hide' else RGB_OUTSIDE_COLOR
        col_rgb = np.tile(np.asarray(drop, float), (len(pts), 1))
        valid = np.zeros(len(pts), np.uint8)         # 1 = 候选点（拿到真实图像 RGB）
        zhead = np.zeros(len(pts), np.uint8)         # 1 = 该像素链的最近点
        znext = np.full(len(pts), -1, np.int32)      # 同像素次近点，无则 -1
        n_occluded = 0
        n_rgb = 0
        if colorable.any():
            idx_c = np.flatnonzero(colorable)        # 局部索引 -> 全局点索引
            pix = np.clip(v[colorable].astype(int), 0, H - 1) * W + \
                  np.clip(u[colorable].astype(int), 0, W - 1)
            zc_c = zc[colorable]
            col_rgb[idx_c] = img[pix // W, pix % W]
            valid[idx_c] = 1
            if USE_ZBUFFER:
                zhead, znext, n_rgb, n_occluded = _z_chain(pix, zc_c, len(pts), idx_c)
            else:
                zhead[idx_c] = 1
                n_rgb = len(idx_c)

    # ---- 辅助几何 ----
    frustum, _ = _frustum_segments(T, K)
    lid = np.array(sc["lidar"], float)
    rings = _ring_segments(lid)
    board_outline = _board_outline_segments(lid)
    cam = np.array(sc["camera"], float)
    cam_in_lidar = (Tlc @ np.hstack([cam, np.ones((4, 1))]).T).T[:, :3]
    err = np.vstack([np.column_stack([lid[i], lid[i] + (cam_in_lidar[i] - lid[i]) * 20.0])
                     for i in range(4)])
    axes_lidar = _axis_segments([0, 0, 0], length=0.35)
    axes_cam = _axis_segments(Tlc[:3, 3], R=Tlc[:3, :3], length=0.25)

    # 重投影误差（前端展示）
    u4, v4, _ = project(lid, T, K, D)
    cam_px = np.array(sc["camera_px"], float)
    err_px = np.sqrt((u4 - cam_px[:, 0]) ** 2 + (v4 - cam_px[:, 1]) ** 2)

    payload = {
        "bag": bag,
        "meta": {
            "n_points": int(len(pts)),
            "n_total": n_total,
            "n_rgb": n_rgb,
            "n_valid": int(valid.sum()),
            "use_roi_crop": bool(USE_ROI_CROP and roi),
            "use_board_filter": bool(USE_BOARD_FILTER),
            "n_board": n_board,
            "use_zbuffer": bool(USE_ZBUFFER),
            "zbuf_drop_mode": ZBUF_DROP_MODE,
            "n_occluded": n_occluded,
            "use_behind_cleanup": bool(USE_BEHIND_CLEANUP),
            "n_behind": n_behind,
            "n_behind_candidates": behind_stats["n_candidates"],
            "n_behind_depth_pixels": behind_stats["n_depth_pixels"],
            "use_intensity_filter": bool(USE_INTENSITY_FILTER),
            "intensity_min_default": int(INTENSITY_MIN_DEFAULT),
            "behind_params": {
                "radius_px": BEHIND_RADIUS_PX,
                "min_gap_m": BEHIND_MIN_GAP,
                "color_tol": BEHIND_COLOR_TOL,
                "plane_resid_m": BEHIND_PLANE_RESID,
                "extent_m": BEHIND_EXTENT_M,
            },
            "uv_offset": [float(du), float(dv)],
            # 相机视角（世界系=雷达系），供前端一键把视角对齐到相机光心
            "camera_pose": {
                "pos": np.asarray(cam_pos, float).round(5).tolist(),
                "target": np.asarray(cam_target, float).round(5).tolist(),
                "up": np.asarray(cam_upv, float).round(5).tolist(),
            },
            "frame_sync": frame_stats is not None,
            "frame_stats": frame_stats,
            "color_mode": color_mode if (color_mode == "accum" or frame_stats is not None) else "accum",
            "rms_px": float(np.sqrt(np.mean(err_px ** 2))),
            "T": np.asarray(T, float).round(6).tolist(),
            "K": np.asarray(K, float).round(4).tolist(),
            "D": np.asarray(D, float).round(6).tolist(),
        },
        "pts": b64(pts),
        "col_int": b64(col_int),
        "col_rgb": b64(col_rgb),
        "rgb_valid": b64(valid.astype(np.float32)),  # 1=候选点(拿到真实RGB), 0=场外/被剔除
        # 深度链：前端按强度阈值沿 zhead->znext 回溯，找该像素最近的有效候选点
        "zhead": b64(zhead.astype(np.float32)),
        "znext": b64_i32(znext),
        # 原始回波强度（N,）：供前端低强度过滤即时重算颜色，不必重传场景
        "intensity": b64(np.asarray(inten, dtype=np.float32)),
        "frustum": b64(frustum),       # LineSegments, (24,3)
        "rings": b64(rings),           # LineSegments, (384,3)
        "board_outline": b64(board_outline),  # LineSegments, (8,3) 标定板矩形轮廓
        "err_lines": b64(err),         # LineSegments, (8,3)
        "axes_lidar": b64(axes_lidar), # LineSegments, (6,3)
        "axes_cam": b64(axes_cam),     # LineSegments, (6,3)
        "spheres_lidar": b64(lid),     # (4,3) 绿球
        "spheres_cam": b64(cam_in_lidar),  # (4,3) 红球
    }
    return payload
