#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ROS2 (Humble) 单文件节点：订阅图像 + 雷达点云 -> 发布映射 RGB 的彩色点云。

外参取自项目 config/calibration.json（标定结果），p_cam = T @ p_lidar。
内参默认用 config/intrinsics.json（第①步棋盘格标定结果）的 K + D，可用 camera_info 覆盖。
两者都从文件加载，文件缺失时回退到本文件顶部的内置值。

=== 真机用法 ===
source /opt/ros/humble/setup.bash
python3 scripts/ros2_colorize_cloud.py
RViz：Fixed Frame 设为点云 frame（laser_link），加 PointCloud2，Topic=/colored_cloud，
      Color Transformer 选 RGB8。

诊断：首帧和每 DIAG_EVERY 帧打印 encoding/分辨率/内参来源/时间戳差/覆盖率。
      SAVE_DEBUG_FRAMES=True 存前 N 帧原图 PNG + 彩色 PLY 供离线核对。
"""
import os
import json
import struct
import zlib

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
import message_filters
from sensor_msgs.msg import Image, PointCloud2, PointField, CameraInfo

# ============================== 配置区 ==============================
IMG_TOPIC      = "/business_vis_image_raw"
PC_TOPIC       = "/points2"
CAM_INFO_TOPIC = ""          # 真机若有 camera_info 可填，覆盖文件内参；留空用写死值
OUT_TOPIC      = "/colored_cloud"
QUEUE_SIZE     = 10
SYNC_SLOP      = 0.05
MAX_POINTS     = 0
OUTSIDE_COLOR  = (70, 70, 70)
USE_ZBUFFER    = True        # 这台相机点云较密，开遮挡剔除避免背景贴到板前
OCCLUDED_DIM   = 0.35
RATE_LIMIT_HZ  = 0
SAVE_DEBUG_FRAMES = False
DEBUG_N        = 2
DEBUG_DIR      = "debug_frames"
DIAG_EVERY     = 100
UV_OFFSET      = (0.0, 0.0)  # 像素微调 (du,dv)，用于验证系统性偏移

# 外参：本目录 5 场景联合标定 output/calibration.json（p_cam = T @ p_lidar）
T_CAM_LIDAR = np.array([
    [-0.0169, -0.9999, -0.0001, -0.0717],
    [ 0.4029, -0.0067, -0.9152, -0.1152],
    [ 0.9151, -0.0155,  0.4029, -0.0445],
    [ 0.0,     0.0,     0.0,     1.0],
], dtype=np.float64)
# 内参兜底（旧 yaml 参数，带畸变）：真机优先用 config/intrinsics.json 或 camera_info
K_FALLBACK = np.array([
    [504.8275466384996, 0.0, 316.74656539171247],
    [0.0, 505.26207887441973, 235.1955082240228],
    [0.0, 0.0, 1.0],
], dtype=np.float64)
D_FALLBACK = np.array([0.05524924, -0.29667292, -0.00071448, 0.00150501, 0.49613685])
# ====================================================================

# 脚本位于 scripts/，配置与调试输出仍放在项目根目录
_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CONFIG_DIR = os.path.join(_HERE, "config")


def load_calibration_files():
    """从 config/ 读取外参与内参；返回 (T, K, D, k_src)。失败时回退到内置值。"""
    T, K, D, k_src = T_CAM_LIDAR.copy(), K_FALLBACK.copy(), D_FALLBACK.copy(), "内置默认值"
    # 外参：config/calibration.json 的 T_cam_lidar
    try:
        with open(os.path.join(_CONFIG_DIR, "calibration.json"), encoding="utf-8") as f:
            r = json.load(f)
        if r.get("T_cam_lidar"):
            T = np.asarray(r["T_cam_lidar"], dtype=np.float64)
    except Exception:
        pass
    # 内参：优先 settings.json 的 GUI 保存值，其次 config/intrinsics.json
    try:
        with open(os.path.join(_CONFIG_DIR, "settings.json"), encoding="utf-8") as f:
            s = json.load(f)
        intri = s.get("intrinsics") or {}
        if intri.get("K") and intri.get("D"):
            K = np.asarray(intri["K"], dtype=np.float64)
            D = np.asarray(intri["D"], dtype=np.float64)
            k_src = "config/settings.json"
    except Exception:
        pass
    if k_src == "内置默认值":
        try:
            with open(os.path.join(_CONFIG_DIR, "intrinsics.json"), encoding="utf-8") as f:
                y = json.load(f)
            K = np.asarray(y["K"], dtype=np.float64)
            D = np.asarray(y["D"], dtype=np.float64)
            k_src = "config/intrinsics.json"
        except Exception:
            pass
    return T, K, D, k_src


# 模块加载时从 config/ 载入：所有引用点（含 CB 回调）自动使用最新标定值
T_CAM_LIDAR, K_FALLBACK, D_FALLBACK, _K_SRC = load_calibration_files()

ROS_DTYPE = {1:'<i1',2:'<u1',3:'<i2',4:'<u2',5:'<i4',6:'<u4',7:'<f4',8:'<f8'}


def distort_xy(x, y, D):
    if D is None or len(D) < 5 or not np.any(np.abs(D) > 1e-12):
        return x, y
    k1, k2, p1, p2, k3 = D[0], D[1], D[2], D[3], D[4]
    r2 = x*x + y*y; r4 = r2*r2; r6 = r4*r2
    radial = 1.0 + k1*r2 + k2*r4 + k3*r6
    xd = x*radial + 2.0*p1*x*y + p2*(r2 + 2.0*x*x)
    yd = y*radial + p1*(r2 + 2.0*y*y) + 2.0*p2*x*y
    return xd, yd


def imgmsg_to_rgb(msg):
    h, w, step = msg.height, msg.width, msg.step
    buf = np.frombuffer(bytes(msg.data), dtype=np.uint8)
    enc = msg.encoding.lower()
    if enc in ("rgb8", "bgr8"):
        arr = buf[:h*step].reshape(h, step)[:, :w*3].reshape(h, w, 3)
        if enc == "bgr8":
            arr = arr[:, :, ::-1].copy()
    elif enc in ("rgba8", "bgra8"):
        arr = buf[:h*step].reshape(h, step)[:, :w*4].reshape(h, w, 4)[:, :, :3]
        if enc == "bgra8":
            arr = arr[:, :, ::-1].copy()
    elif enc in ("mono8", "8uc1"):
        g = buf[:h*step].reshape(h, step)[:, :w]
        arr = np.repeat(g[:, :, None], 3, axis=2)
    else:
        raise RuntimeError(f"unsupported image encoding: {msg.encoding}")
    return np.ascontiguousarray(arr)


def get_field(msg, name):
    f = next((x for x in msg.fields if x.name == name), None)
    if f is None or msg.point_step <= 0:
        return None
    n = len(msg.data) // msg.point_step
    if n == 0:
        return None
    return np.ndarray((n,), dtype=np.dtype(ROS_DTYPE[f.datatype]),
                      buffer=bytes(msg.data), offset=f.offset, strides=(msg.point_step,))


def parse_xyz(msg):
    x, y, z = get_field(msg, "x"), get_field(msg, "y"), get_field(msg, "z")
    if x is None or y is None or z is None:
        raise RuntimeError("pointcloud missing x/y/z")
    pts = np.column_stack([x, y, z]).astype(np.float64)
    finite = np.isfinite(pts).all(axis=1)
    return pts[finite]


def colorize(pts, img, K, D):
    n = len(pts)
    colors = np.tile(np.asarray(OUTSIDE_COLOR, np.uint8), (n, 1))
    stat = dict(n=n, n_inb=0)
    if n == 0:
        return colors, stat
    ph = np.column_stack([pts, np.ones(n)]) @ T_CAM_LIDAR.T
    z = ph[:, 2]
    ok = z > 0.05
    x = np.full(n, np.nan); y = np.full(n, np.nan)
    x[ok] = ph[ok, 0] / z[ok]; y[ok] = ph[ok, 1] / z[ok]
    xd, yd = distort_xy(x, y, D)
    u = K[0, 0]*xd + K[0, 2] + UV_OFFSET[0]
    v = K[1, 1]*yd + K[1, 2] + UV_OFFSET[1]
    H, W = img.shape[:2]
    inb = ok & np.isfinite(u) & np.isfinite(v) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    stat["n_inb"] = int(inb.sum())
    if not inb.any():
        return colors, stat
    ui, vi = u[inb].astype(np.int32), v[inb].astype(np.int32)
    colors[inb] = img[vi, ui]
    if USE_ZBUFFER:
        pix = vi*W + ui
        order = np.lexsort((z[inb], pix))
        ps = pix[order]
        first = np.r_[True, ps[1:] != ps[:-1]]
        gidx = np.flatnonzero(inb)[order[first]]
        dimmed = inb.copy(); dimmed[gidx] = False
        colors[dimmed] = (colors[dimmed].astype(np.float32)*OCCLUDED_DIM).astype(np.uint8)
    return colors, stat


def make_cloud(header, pts, colors):
    n = len(pts)
    rgb_u32 = ((colors[:, 0].astype(np.uint32) << 16) |
               (colors[:, 1].astype(np.uint32) << 8) | colors[:, 2].astype(np.uint32))
    fields = [
        PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
        PointField(name="rgb", offset=12, datatype=PointField.FLOAT32, count=1),
    ]
    arr = np.empty((n, 4), np.float32)
    arr[:, :3] = pts.astype(np.float32)
    arr[:, 3] = rgb_u32.view(np.float32)
    return PointCloud2(header=header, height=1, width=n, fields=fields,
                       is_bigendian=False, point_step=16, row_step=16*n,
                       data=arr.tobytes(), is_dense=False)


def _save_png(path, rgb):
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t+d) & 0xffffffff)
    data = b"\x89PNG\r\n\x1a\n"
    data += chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
    data += chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
    open(path, "wb").write(data)


def _save_ply(path, pts, colors):
    with open(path, "w", encoding="utf-8") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(pts)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        for (x, y, z), (r, g, b) in zip(pts, colors):
            f.write(f"{x:.4f} {y:.4f} {z:.4f} {int(r)} {int(g)} {int(b)}\n")


class Colorizer(Node):
    def __init__(self):
        super().__init__("cloud_rgb_colorizer")
        self.pub = self.create_publisher(PointCloud2, OUT_TOPIC, 2)
        self.K = K_FALLBACK.copy(); self.D = D_FALLBACK.copy(); self.k_src = _K_SRC
        if CAM_INFO_TOPIC:
            self.create_subscription(CameraInfo, CAM_INFO_TOPIC, self.cb_info, 1)
        self.frame = 0
        self.first_diag = False
        self.debug_dir = os.path.join(_HERE, DEBUG_DIR)
        si = message_filters.Subscriber(self, Image, IMG_TOPIC, qos_profile=qos_profile_sensor_data)
        sp = message_filters.Subscriber(self, PointCloud2, PC_TOPIC, qos_profile=qos_profile_sensor_data)
        ts = message_filters.ApproximateTimeSynchronizer([si, sp], QUEUE_SIZE, SYNC_SLOP)
        ts.registerCallback(self.cb)
        self.get_logger().info(f"RGB colorizer started: {IMG_TOPIC} + {PC_TOPIC} -> {OUT_TOPIC}")
        self.get_logger().info(f"内参来源={self.k_src}  T_cam_lidar=\n{T_CAM_LIDAR}\nK=\n{self.K}\nD={self.D}")

    def cb_info(self, msg):
        try:
            if CAM_INFO_TOPIC and abs(msg.k[0]) > 1e-3:
                self.K = np.asarray(msg.k, float).reshape(3, 3)
                self.D = np.asarray(msg.d, float)
                self.k_src = "camera_info"
        except Exception as e:
            self.get_logger().warn(f"camera_info parse: {e}")

    def cb(self, img_msg, pc_msg):
        self.frame += 1
        try:
            img = imgmsg_to_rgb(img_msg)
            pts = parse_xyz(pc_msg)
            if MAX_POINTS > 0 and len(pts) > MAX_POINTS:
                pts = pts[np.random.choice(len(pts), MAX_POINTS, replace=False)]
            colors, stat = colorize(pts, img, self.K, self.D)
            self.pub.publish(make_cloud(pc_msg.header, pts, colors))
            if (not self.first_diag) or self.frame % DIAG_EVERY == 0:
                self.first_diag = True
                dt = (img_msg.header.stamp.nanosec - pc_msg.header.stamp.nanosec) / 1e9 \
                      + (img_msg.header.stamp.sec - pc_msg.header.stamp.sec)
                self.get_logger().info(
                    f"[诊断] frame={self.frame} img={img_msg.encoding} {img.shape[1]}x{img.shape[0]} "
                    f"K来源={self.k_src} fx={self.K[0,0]:.2f} cx={self.K[0,2]:.2f} cy={self.K[1,2]:.2f} "
                    f"D={np.round(self.D,3).tolist()} dt(img-pc)={dt*1000:.1f}ms "
                    f"覆盖={stat['n_inb']}/{stat['n']} ({100*stat['n_inb']/max(stat['n'],1):.1f}%)")
            if SAVE_DEBUG_FRAMES and self.frame <= DEBUG_N:
                os.makedirs(self.debug_dir, exist_ok=True)
                tag = f"debug_frame_{self.frame:03d}"
                _save_png(f"{self.debug_dir}/{tag}_img.png", img)
                _save_ply(f"{self.debug_dir}/{tag}_cloud.ply", pts, colors)
        except Exception as e:
            self.get_logger().warn(f"colorize failed: {e}")


def main():
    rclpy.init()
    node = Colorizer()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
