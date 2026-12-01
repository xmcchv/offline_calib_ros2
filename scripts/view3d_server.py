"""
浏览器交互式 3D 标定可视化（ROS2 版）。

Flask 后端提供点云 + 几何数据，前端 Three.js 渲染，鼠标可自由拖动旋转/缩放/平移。
两种视图：
  · 几何校验视图：强度着色点云 + 相机视锥 + 圆心球 + 拟合孔环 + 误差线 + 坐标系（参考图那样）
  · RGB 彩色点云：用标定外参把整张图像颜色映射到点云（含畸变），辅助元素可选叠加

启动：
    python scripts/view3d_server.py
然后浏览器打开 http://127.0.0.1:5090 （默认自动打开）。

数据用 little-endian float32 + base64 传输，体积比 JSON 小很多。
"""
import base64
import json
import os
import sys
import webbrowser

import numpy as np
import cv2
from flask import Flask, jsonify, Response, send_from_directory, request

# 从 scripts/ 直接运行时，让项目根目录也可导入（config / validate）
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from config import DATA_DIR, OUT_DIR, IMAGE_WIDTH, IMAGE_HEIGHT
import config as CFG
from validate import load_result, image_for, project

WEB_DIR = os.path.join(HERE, "web_3d")

app = Flask(__name__, static_folder=None)
PORT = 5090

_RESULT = None
_SCENE_CACHE = {}


def _result():
    global _RESULT
    if _RESULT is None:
        _RESULT = load_result()
    return _RESULT


def b64(a):
    """numpy 数组 -> base64(float32 little-endian)，前端用 Float32Array 还原。"""
    a = np.ascontiguousarray(np.asarray(a, dtype="<f4"))
    return base64.b64encode(a.tobytes()).decode("ascii")


def intensity_colors(inten):
    t = np.clip((np.asarray(inten, float) - 40.0) / 100.0, 0, 1)
    return np.column_stack([t, 1.0 - t, np.full_like(t, 0.35)])


def _frustum_segments(T, K, z_near=0.25, z_far=3.5):
    """返回视锥 12 条边的线段端点 (24,3)，已变换到雷达系。"""
    Tlc = np.linalg.inv(np.asarray(T, float))
    fx, fy = K[0][0], K[1][1]
    cx, cy = K[0][2], K[1][2]
    w, h = IMAGE_WIDTH, IMAGE_HEIGHT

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
    """用 4 个雷达圆孔中心拟合板面，画标定板矩形轮廓（线段数组，雷达系）。

    按实际边长区分宽/高（不依赖圆心编号顺序）：从 c[0] 的两条邻边中，较长边(≈dw)
    为板宽轴 u 配 half_w，较短边(≈dh)为板高轴 v 配 half_h。雷达侧 sort_ccw 排序
    与相机侧编号不同（实测 c0→c1≈0.39=高、c0→c3≈0.50=宽），硬编码索引会转 90°。
    返回 (8,3) 线段端点，4 条边。尺寸取 config.BOARD_HALF_W/H（真实白板半尺寸）。
    """
    if half_w is None:
        half_w = CFG.BOARD_HALF_W
    if half_h is None:
        half_h = CFG.BOARD_HALF_H
    c4 = np.asarray(lidar_centers, float)
    c = c4.mean(0)
    dists = [np.linalg.norm(c4[i] - c4[0]) for i in (1, 2, 3)]
    near = sorted(range(1, 4), key=lambda i: dists[i - 1])[:2]
    e_a, e_b = c4[near[0]] - c4[0], c4[near[1]] - c4[0]
    la, lb = np.linalg.norm(e_a), np.linalg.norm(e_b)
    e_wide, e_high = (e_a, e_b) if la >= lb else (e_b, e_a)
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


def build_scene(bag, max_points=60000):
    """构造一个场景的全部 3D 数据（二进制 base64 编码）。"""
    r = _result()
    T = np.array(r["T_cam_lidar"], float)
    K = np.array(r["K"], float)
    D = np.array(r.get("D", [0, 0, 0, 0, 0]), float)
    Tlc = np.linalg.inv(T)

    sc = next((s for s in r["scenes"] if s["bag"] == bag), None)
    if sc is None:
        raise ValueError(f"unknown bag: {bag}")

    # ---- 点云：ROI 内 + 降采样 ----
    a = np.load(f"{DATA_DIR}/{bag}_cloud.npy")
    roi = sc.get("roi")
    if roi:
        xmin, xmax, ymin, ymax, zmin, zmax = roi
        m = ((a[:, 0] >= xmin) & (a[:, 0] <= xmax) &
             (a[:, 1] >= ymin) & (a[:, 1] <= ymax) &
             (a[:, 2] >= zmin) & (a[:, 2] <= zmax))
        p = a[m]
    else:
        p = a
    if len(p) > max_points:
        p = p[np.linspace(0, len(p) - 1, max_points).astype(int)]
    pts = p[:, :3].astype(float)
    inten = p[:, 3]

    # ---- 两套颜色 ----
    col_int = intensity_colors(inten)
    img = cv2.cvtColor(cv2.imread(image_for(bag)), cv2.COLOR_BGR2RGB).astype(np.float64) / 255.0
    H, W = img.shape[:2]
    u, v, _ = project(pts, T, K, D)  # 含畸变
    inb = (np.isfinite(u) & np.isfinite(v) &
           (u >= 0) & (u < W) & (v >= 0) & (v < H))
    col_rgb = np.full((len(pts), 3), 0.30)
    col_rgb[inb] = img[np.clip(v[inb].astype(int), 0, H - 1),
                       np.clip(u[inb].astype(int), 0, W - 1)]
    n_rgb = int(inb.sum())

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
            "n_rgb": n_rgb,
            "rms_px": float(np.sqrt(np.mean(err_px ** 2))),
            "T": np.asarray(T, float).round(6).tolist(),
            "K": np.asarray(K, float).round(4).tolist(),
            "D": np.asarray(D, float).round(6).tolist(),
        },
        "pts": b64(pts),
        "col_int": b64(col_int),
        "col_rgb": b64(col_rgb),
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


@app.route("/")
def index():
    return send_from_directory(WEB_DIR, "index.html")


@app.route("/vendor/<path:fn>")
def vendor(fn):
    return send_from_directory(os.path.join(WEB_DIR, "vendor"), fn)


@app.route("/api/scenes")
def api_scenes():
    r = _result()
    scenes = []
    for s in r["scenes"]:
        n = os.path.exists(f"{DATA_DIR}/{s['bag']}_cloud.npy")
        scenes.append({
            "bag": s["bag"],
            "ready": bool(n),
            "n_centers": len(s.get("lidar", [])),
        })
    return jsonify({"scenes": scenes})


@app.route("/api/scene")
def api_scene():
    bag = request.args.get("bag", "")
    max_points = int(request.args.get("max_points", "60000"))
    try:
        data = build_scene(bag, max_points)
        return Response(json.dumps(data, ensure_ascii=False), mimetype="application/json")
    except Exception as e:
        return jsonify({"error": str(e)}), 400


def main():
    import argparse
    ap = argparse.ArgumentParser(description="浏览器交互式 3D 标定可视化（ROS2）")
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--no-browser", action="store_true", help="不自动打开浏览器")
    args = ap.parse_args()
    print(f"[view3d] ROS2 浏览器 3D 可视化启动: http://127.0.0.1:{args.port}")
    print("[view3d] Ctrl+C 退出")
    if not args.no_browser:
        try:
            webbrowser.open(f"http://127.0.0.1:{args.port}")
        except Exception:
            pass
    app.run(host="127.0.0.1", port=args.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
