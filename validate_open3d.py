"""校验二：Open3D 交互式可视化校验（支持着色模式切换，ROS2 版）。

所有几何体都在同一雷达坐标系下：
  - 标定板附近点云，三种着色：1=强度 2=RGB映射 3=高度
  - 4 个雷达检测圆心（绿球）+ 圆孔拟合圆环（青色）
  - 4 个相机圆心反变换到雷达系（红球）+ 误差连线（放大 20 倍）
  - 相机视锥与坐标系

RGB 映射的投影用含畸变的 project()（内参来自 config/intrinsics.json，D 非零）。

用法：
    python validate_open3d.py                                  # 交互窗口，按 1/2/3 切换
    python validate_open3d.py --color-mode rgb                 # 以 RGB 映射启动
    python validate_open3d.py --no-gui                         # 仅数值+2D图
    python validate_open3d.py --bag rosbag2_2026_11_17-17_28_52 --save-render --color-mode rgb
"""
import argparse
import os

import numpy as np
import cv2

try:
    import open3d as o3d
except ImportError:
    o3d = None

from config import DATA_DIR, OUT_DIR, ROI_DB, IMAGE_WIDTH, IMAGE_HEIGHT, K_BAG, D_BAG
from validate import load_result, evaluate, draw_overlay, image_for, project


def make_sphere(center, color, radius=0.022):
    m = o3d.geometry.TriangleMesh.create_sphere(radius=radius, resolution=12)
    m.translate(np.asarray(center, dtype=float))
    m.paint_uniform_color(color)
    return m


def make_frustum(T_cam_lidar, K, w=IMAGE_WIDTH, h=IMAGE_HEIGHT,
                 z_near=0.25, z_far=3.5, color=(0.15, 0.55, 0.95)):
    """由内参构造相机视锥，用 T 的逆变换放到雷达系。"""
    Tlc = np.linalg.inv(np.asarray(T_cam_lidar, dtype=float))
    fx, fy = K[0][0], K[1][1]
    cx, cy = K[0][2], K[1][2]

    def corners(z):
        return np.array([
            [(0 - cx) / fx * z, (0 - cy) / fy * z, z],
            [(w - cx) / fx * z, (0 - cy) / fy * z, z],
            [(w - cx) / fx * z, (h - cy) / fy * z, z],
            [(0 - cx) / fx * z, (h - cy) / fy * z, z],
        ])

    pts = np.vstack([corners(z_near), corners(z_far)])
    pts_l = (Tlc @ np.hstack([pts, np.ones((8, 1))]).T).T[:, :3]
    ls = o3d.geometry.LineSet()
    ls.points = o3d.utility.Vector3dVector(pts_l)
    ls.lines = o3d.utility.Vector2iVector([
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ])
    ls.paint_uniform_color(color)
    return ls


def _jet(t):
    t = np.clip(t, 0, 1)
    return np.column_stack([
        np.clip(1.5 - np.abs(4 * t - 3), 0, 1),
        np.clip(1.5 - np.abs(4 * t - 2), 0, 1),
        np.clip(1.5 - np.abs(4 * t - 1), 0, 1),
    ])


class CloudColorizer:
    """预计算同一批点的着色，供窗口内交互切换。RGB 模式全点映射、无板面过滤。"""

    def __init__(self, cloud_path, roi, T, K, D, bag, max_points=50000):
        a = np.load(cloud_path)
        x, y, z = a[:, 0], a[:, 1], a[:, 2]
        if roi:
            xmin, xmax, ymin, ymax, zmin, zmax = roi
            m = ((x >= xmin) & (x <= xmax) &
                 (y >= ymin) & (y <= ymax) &
                 (z >= zmin) & (z <= zmax))
            p = a[m]
        else:
            r = np.sqrt(x*x + y*y + z*z)
            p = a[(x > 1.0) & (x < 5.0) & (r < 8.0)]
            zmin, zmax = z.min(), z.max()
        if len(p) > max_points:
            p = p[np.linspace(0, len(p) - 1, max_points).astype(int)]
        self.pts = p[:, :3].astype(float)
        self.inten = p[:, 3]

        self.pc = o3d.geometry.PointCloud()
        self.pc.points = o3d.utility.Vector3dVector(self.pts)

        t = np.clip((self.inten - 40.0) / 100.0, 0, 1)
        inten_col = np.column_stack([t, 1.0 - t, np.full_like(t, 0.35)])
        tz = np.clip((self.pts[:, 2] - zmin) / max(zmax - zmin, 1e-6), 0, 1)
        height_col = _jet(tz)

        # RGB 映射：全部点投到相机图像，落在图像内就采样真实像素色（含畸变）
        img_f = image_for(bag)
        img = cv2.cvtColor(cv2.imread(img_f), cv2.COLOR_BGR2RGB).astype(np.float64) / 255.0
        u, v, _ = project(self.pts, T, K, D)
        H, W = img.shape[:2]
        inb = (np.isfinite(u) & np.isfinite(v) &
               (u >= 0) & (u < W) & (v >= 0) & (v < H))
        rgb_col = np.full((len(self.pts), 3), 0.30)
        rgb_col[inb] = img[np.clip(v[inb].astype(int), 0, H - 1),
                           np.clip(u[inb].astype(int), 0, W - 1)]
        self.n_rgb = int(inb.sum())

        self.modes = {"intensity": inten_col, "height": height_col, "rgb": rgb_col}
        self.set_mode("intensity")

    def set_mode(self, mode):
        self.mode = mode
        self.pc.colors = o3d.utility.Vector3dVector(self.modes[mode])


def hole_rings(lidar_centers, radius=0.115, color=(0.0, 0.8, 0.8), nseg=48):
    c = np.asarray(lidar_centers, float)
    e1, e2 = c[1] - c[0], c[3] - c[0]
    normal = np.cross(e1, e2)
    normal /= np.linalg.norm(normal)
    ref = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(normal, ref)) > 0.9:
        ref = np.array([1.0, 0.0, 0.0])
    u = np.cross(normal, ref); u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    pts, lines = [], []
    for k, center in enumerate(c):
        ang = np.linspace(0, 2 * np.pi, nseg, endpoint=False)
        ring = center + radius * (np.cos(ang)[:, None] * u + np.sin(ang)[:, None] * v)
        pts.append(ring)
        lines.extend([(k * nseg + i, k * nseg + (i + 1) % nseg) for i in range(nseg)])
    ls = o3d.geometry.LineSet()
    ls.points = o3d.utility.Vector3dVector(np.vstack(pts))
    ls.lines = o3d.utility.Vector2iVector(lines)
    ls.paint_uniform_color(color)
    return ls


def error_lines(lidar_centers, cam_in_lidar, scale=20.0):
    a = np.asarray(lidar_centers, float)
    b = a + (np.asarray(cam_in_lidar, float) - a) * scale
    ls = o3d.geometry.LineSet()
    ls.points = o3d.utility.Vector3dVector(np.vstack([a, b]))
    ls.lines = o3d.utility.Vector2iVector([(i, i + 4) for i in range(4)])
    ls.paint_uniform_color((1.0, 0.25, 0.0))
    return ls


def build_geometries(item, result, error_scale=20.0, color_mode="intensity"):
    T = np.array(result["T_cam_lidar"], float)
    K = np.array(result["K"], float)
    D = np.array(result.get("D", [0, 0, 0, 0, 0]), float)
    Tlc = np.linalg.inv(T)
    lid = np.array(item["lidar"], float)
    cam = np.array(item["camera"], float)
    cam_in_lidar = (Tlc @ np.hstack([cam, np.ones((4, 1))]).T).T[:, :3]

    roi = next((s.get("roi") for s in result["scenes"] if s["bag"] == item["bag"]), None)
    colorizer = CloudColorizer(f"{DATA_DIR}/{item['bag']}_cloud.npy",
                               roi, T, K, D, item["bag"])
    colorizer.set_mode(color_mode)
    geoms = [colorizer.pc, make_frustum(T, K)]
    cf_lidar = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.35, origin=[0, 0, 0])
    cf_cam = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.25, origin=[0, 0, 0])
    cf_cam.transform(Tlc)
    geoms += [cf_lidar, cf_cam, hole_rings(lid)]
    for p in lid:
        geoms.append(make_sphere(p, (0.0, 0.9, 0.0)))
    for p in cam_in_lidar:
        geoms.append(make_sphere(p, (1.0, 0.0, 0.0), radius=0.018))
    geoms.append(error_lines(lid, cam_in_lidar, error_scale))
    return geoms, colorizer


def show(geoms, bag, save_render=False, colorizer=None):
    if o3d is None:
        print("Open3D 未安装，跳过可视化窗口。")
        return
    try:
        if save_render:
            vis = o3d.visualization.Visualizer()
            vis.create_window(window_name=f"Calib check - {bag}", width=1280, height=720)
            for g in geoms:
                vis.add_geometry(g)
            vis.get_render_option().point_size = 2.0
            vis.poll_events(); vis.update_renderer()
            mode = colorizer.mode if colorizer else "cloud"
            out = os.path.join(OUT_DIR, f"open3d_{bag}_{mode}.png")
            vis.capture_screen_image(out)
            vis.destroy_window()
            print(f"Saved render: {out}")
        else:
            vis = o3d.visualization.VisualizerWithKeyCallback()
            vis.create_window(window_name=f"Calib check - {bag}  [1=强度 2=RGB 3=高度]",
                              width=1280, height=720)
            for g in geoms:
                vis.add_geometry(g)
            vis.get_render_option().point_size = 2.0
            if colorizer:
                def make_cb(mode):
                    def cb(_vis):
                        colorizer.set_mode(mode)
                        vis.update_geometry(colorizer.pc)
                        vis.update_renderer()
                        print(f"[着色切换] {mode}")
                    return cb
                vis.register_key_callback(ord("1"), make_cb("intensity"))
                vis.register_key_callback(ord("2"), make_cb("rgb"))
                vis.register_key_callback(ord("3"), make_cb("height"))
                print(f"窗口内按 1=强度 / 2=RGB映射 / 3=高度 切换着色 "
                      f"(RGB 有效点 {colorizer.n_rgb}/{len(colorizer.pts)})")
            vis.run()
            vis.destroy_window()
    except Exception as e:
        print(f"Open3D 窗口打开失败（可能是无显示环境）: {e}")


def main():
    ap = argparse.ArgumentParser(description="Open3D 标定校验（可切换着色，ROS2）")
    ap.add_argument("--no-gui", action="store_true", help="不打开 Open3D 窗口")
    ap.add_argument("--bag", default=None, help="只校验指定 bag")
    ap.add_argument("--save-render", action="store_true", help="保存 Open3D 渲染截图")
    ap.add_argument("--error-scale", type=float, default=20.0)
    ap.add_argument("--color-mode", default="intensity",
                    choices=["intensity", "rgb", "height"])
    args = ap.parse_args()

    result = load_result()
    D = np.array(result.get("D", [0, 0, 0, 0, 0]))
    evals = evaluate(result)
    T = np.array(result["T_cam_lidar"], float)
    K = np.array(result["K"], float)

    for item in evals:
        if args.bag and args.bag != item["bag"]:
            continue
        op = os.path.join(OUT_DIR, f"overlay_{item['bag']}.png")
        n = draw_overlay(item, T, K, D, f"{DATA_DIR}/{item['bag']}_cloud.npy", op)
        print(f"Saved 2D overlay: {op} ({n} points)")
        if not args.no_gui:
            geoms, colorizer = build_geometries(item, result, args.error_scale, args.color_mode)
            print(f"Open3D: 绿球=雷达圆心, 红球=相机圆心(反变换), 青环=拟合孔, "
                  f"蓝框=相机视锥, 橙线=误差×{args.error_scale:g}, 着色={args.color_mode}")
            show(geoms, item["bag"], args.save_render, colorizer)


if __name__ == "__main__":
    main()
