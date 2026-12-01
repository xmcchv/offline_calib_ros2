# -*- coding: utf-8 -*-
"""GUI 共享常量、任务状态与配置同步。

所有路由模块都从这里取同一份 JOB/CB_JOB 和 RGB 映射参数，避免互相导入 Blueprint。
"""
import os

import config as CFG

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEB_3D_DIR = os.path.join(HERE, "web_3d")

# ---- RGB 彩色点云映射：逐像素 z-buffer（深度测试）----
# True  = 所有点投影到 uv 并保存相机系深度 z；同一个 uv 像素只保留 z 最小(离相机最近)
#         的点取该像素的真实 RGB，被遮挡的远点丢弃颜色资格 —— 直接修复
#         "前景/背景像素互相污染"（远处地面点抢走板子/前景像素颜色）。
# False = 逐点直接取色，不做深度测试（早期行为，会有串色）。
USE_ZBUFFER = True
# 被遮挡远点的呈现方式（它对应的像素被前景占据，本身拿不到合法颜色）：
#   'gray' = 中性灰（默认，保持全部点云可见，明确表示"此点颜色不可靠"）
#   'hide' = 前端真正不渲染被遮挡点（坐标移到视锥外，不是染背景色），场景少约 6% 的点
ZBUF_DROP_MODE = 'gray'

# ---- 板面过滤：RGB 视图只显示真正打在标定板上的点 ----
# True  = 用 4 个雷达圆心拟合板面平面，剔除地面/天花板/板后背景点，
#         使 RGB 彩色点云里每个可见点都正确映射到板面，不再出现上边缘串色。
# False = 显示 ROI 内全部点（早期行为，板外点取到背景色）。
USE_BOARD_FILTER = False

# ---- 是否按标定 ROI 裁剪点云 ----
# False = 用全部点云（不做任何 ROI 裁剪），整张图像映射到全部点，看完整场景。
# True  = 只取标定 ROI 内的点（早期行为）。
USE_ROI_CROP = False
# 浏览器渲染抽样上限：原始点云每场景 460万~580万点，WebGL 无法全量渲染，
# 故对【全部点云】做均匀抽样（按时间索引 linspace，空间分布均匀）。
# 默认 80 万：与可视化报告图一致，投影进图像的候选点才足够密；
# 低强度过滤由前端沿深度链回溯，不依赖后端预过滤。
# 可用 URL 参数 ?max_points= 覆盖；调小更快但彩色点会明显变稀。
DEFAULT_MAX_POINTS = 800000
# RGB 视图中投影到图像外的点用的颜色（中性灰，不是隐藏，保证全部点云可见）
RGB_OUTSIDE_COLOR = (0.30, 0.30, 0.30)

BOARD_PLANE_TH = 0.06      # 点到板面平面的最大距离 (m)
# 圆心矩形外的板边缘余量 (m)。4 个圆孔中心只围住板子中间约 1/3，需外扩才能覆盖整板。
# 关键权衡：0.40 会把板子外面一圈点也圈进来（投影落到板外背景像素、取到背景色，
# 实测投到板外 8.8%~17.4%）；0.25 时投到板外降到 0%~3.7%、暗色点仅剩 ArUco/圆孔
# 真实颜色，同时点数仍是 0.10 的 2.7 倍（覆盖整板）。故取 0.25。
BOARD_MARGIN = 1.0
RGB_HIDDEN_COLOR = (0.059, 0.078, 0.098)  # 被剔除点的占位色；前端「隐藏」靠不渲染该点，不依赖此颜色

# ---- 低强度点云上色过滤（前端滑动条）----
# 雷达波束扫到标定板边缘时只有部分能量打在板上，回波强度骤降到板内的 1/10 左右
# （实测板内中位 93、板边外 1cm 中位 7），但 3D 坐标仍贴着板边，渲染时和板连成一片、
# 却取到背景 RGB。强度低于阈值的点不参与上色（按"视场外点云"方式着色）。
# 默认开启、默认阈值 30：可去掉大部分板边毛边，板内仅约 7% 的暗点（二维码/圆孔）受影响。
USE_INTENSITY_FILTER = True
INTENSITY_MIN_DEFAULT = 30

# ---- 通用「物体后染色点」剔除 ----
# 问题：背景点位于某个前景物体后方，投影却落在该物体的像素上，于是取到前景颜色
# （典型现象：墙/天花板点被染成标定板的白色）。z-buffer 只能处理同一像素上有多个
# 点的情况；当前景点稀疏、该像素只有背景点一个时，深度测试无能为力。
#
# 通用策略（不依赖标定板、不依赖白色/亮度、不需要 ROI）：
#   1. 用全部点云建立图像逐像素最小深度图，再做邻域 min 滤波得到"附近有更近表面"的
#      证据；
#   2. 对深度明显偏大的点，取其投影邻域里所有更近的深度样本，用它们相机系 3D 坐标
#      拟合一块局部表面片（SVD 平面）；
#   3. 把相机到该点的射线与这块表面片求交，要求交点在表面片实际覆盖范围内；
#   4. 颜色一致性：该点像素颜色必须与前景表面颜色接近（否则说明它并没有被这个前景
#      物体染色，例如近处地面恰好在邻域里，不能算遮挡）。
#   四条同时成立才判为"物体后染色点"，在取色前移出 colorable（呈现为中性灰）。
# 局限：前景物体必须至少被雷达扫到几个点；完全无雷达回波的物体只能靠 RGB-D 或
# 语义分割判断，纯几何/颜色方法无法恢复其遮挡关系。
USE_BEHIND_CLEANUP = True
BEHIND_OCCLUDER_MAX_POINTS = 800000  # 建深度图用的全量点云抽样上限（0=用全部点）
BEHIND_RADIUS_PX = 6       # 前景表面搜索半径 (px)，覆盖稀疏扫描间隙
BEHIND_MIN_GAP = 2.00      # 点与前景表面的最小深度差 (m)，默认取保守值
BEHIND_COLOR_TOL = 0.12    # 与前景表面颜色一致的最大 RGB 距离 (0~1.73)
BEHIND_PLANE_RESID = 0.03  # 局部表面片平面拟合的中位残差上限 (m)
BEHIND_EXTENT_M = 0.08     # 射线交点允许超出表面片实际范围的外扩 (m)
BEHIND_MIN_SAMPLES = 4     # 拟合局部表面片所需的最少更近样本数
# 同表面保护：若候选点与"遮挡物"在 3D 上很近，说明它就在该表面上（斜面/同物体），
# 只是邻域最近深度取到了更靠前的一小段，不能当成"被挡住"。典型误伤：倾斜的板面。
BEHIND_SAME_SURFACE_R = 0.25  # (m)，怀疑点与该表面片任何样本近于此距离则保留
# 离线点云是整段 bag 的累计点，而图像只有一帧：其它时刻的近处回波会投影进当前
# 图像，成为"幽灵遮挡物"。限制前景深度必须落在候选点深度的合理区间内，避免
# 把 0.9m 的跨帧地面点当成 2.2m 板面点的遮挡物。
BEHIND_MIN_OCC_RATIO = 0.40   # z_occ >= 0.40 * z_point
BEHIND_MAX_GAP_M = 6.00       # 且 z_point - z_occ <= 6.00 m

# 全局任务状态
JOB = dict(running=False, log=[], result=None, progress=0, total=0, done=False)
# 内参标定独立任务状态（与外参 JOB 解耦，流水线第①步）
CB_JOB = dict(running=False, log=[], result=None, done=False, error=None)
# 数据采集任务状态（流水线第⓪步：话题录制 / 棋盘格采集，共用一套日志）
ACQ_JOB = dict(running=False, kind='', log=[], result=None, done=False, error=None)
# 可视化图片输出任务状态（流水线第③步：静态复合图批量生成）
VIZ_JOB = dict(running=False, log=[], result=None, done=False, error=None)


def log(msg):
    JOB["log"].append(str(msg))
    if len(JOB["log"]) > 500:
        JOB["log"] = JOB["log"][-500:]


def _dir_size_mb(path):
    total = 0
    for root, _, files in os.walk(path):
        for fn in files:
            try:
                total += os.path.getsize(os.path.join(root, fn))
            except OSError:
                pass
    return round(total / 1e6, 1)


def _apply_config(cfg):
    """把 GUI 编辑的参数写回 config 模块（仅进程内），供检测函数读取。
    持久化由调用方（/api/config POST）显式完成；这里只负责进程内同步。
    """
    def setf(name, val):
        if name in cfg and cfg[name] is not None:
            setattr(CFG, name, val)
    for k in ["K_BAG", "D_BAG", "IMG_TOPIC", "PC_TOPIC"]:
        setf(k, cfg.get(k))
    if cfg.get("geometry"):
        # BOARD_W/H 是全尺寸，转半尺寸；其余按 GEOMETRY_KEYS 映射
        CFG.apply_geometry(cfg["geometry"], persist=False)
    if cfg.get("ROI_DB"):
        CFG.ROI_DB = cfg["ROI_DB"]
    # 同步 auto_config/calibrate 里 from config import 的副本
    import auto_config, camera_detect, lidar_detect, calibrate
    for m in (auto_config, camera_detect, lidar_detect, calibrate):
        for k in ["K_BAG", "D_BAG", "MARKER_SIZE", "DELTA_WIDTH_QR", "DELTA_HEIGHT_QR",
                  "DELTA_WIDTH_CIRC", "DELTA_HEIGHT_CIRC", "CIRCLE_RADIUS", "ARUCO_IDS",
                  "ROI_DB", "IMG_TOPIC", "PC_TOPIC"]:
            if hasattr(m, k) and hasattr(CFG, k):
                setattr(m, k, getattr(CFG, k))
