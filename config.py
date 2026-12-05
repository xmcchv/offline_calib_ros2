"""ROS2 离线 FAST-Calib 标定的统一配置。

目录约定：
  config/  —— 配置文件与标定结果（intrinsics.json / calibration.json / settings.json）
  data/    —— 数据（rosbag2 / calib_extract / calib_imgs / calib_marked）
  output/  —— 派生输出（重投影叠加图 / 预览图 / debug 图）

运行时可在 GUI 修改的配置（bag 根目录、标定板几何、内参 K/D、人工确认 ROI）
统一持久化到 config/settings.json，进程重启后自动加载。
"""
import glob
import json
import os
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
CONFIG_DIR = os.path.join(ROOT, "config")
DATA_ROOT = os.path.join(ROOT, "data")
DATA_DIR = os.path.join(DATA_ROOT, "calib_extract")        # 抽取出的图像/点云
IMG_DIR = os.path.join(DATA_ROOT, "calib_imgs")            # 棋盘格原图
MARKED_DIR = os.path.join(DATA_ROOT, "calib_marked")       # 标注后的棋盘格图
OUT_DIR = os.path.join(ROOT, "output")                     # 派生输出（叠加图等）
BAG_ROOT_DEFAULT = os.path.join(DATA_ROOT, "rosbag2")      # rosbag2 父目录
HAND_EYE_DATA_DIR = os.path.join(DATA_ROOT, "hand_eye")     # 手眼抽取数据（与相机-雷达隔离）

# ---------- 路径作用域（scope）----------
# 每条流水线/方法各自持有 bag 根目录与抽取数据目录，互不串扰：
#   intrinsic 相机内参取图；a/b/c 相机-雷达外参三方法；hand_eye 手眼标定。
# 运行时由 API 层按请求的 scope 调用 set_active_scope()，把 BAG_ROOT/DATA_DIR
# 指向该作用域的镜像；下游模块继续读 CFG.BAG_ROOT/CFG.DATA_DIR，无需逐个改签名。
SCOPES = ("intrinsic", "a", "b", "c", "hand_eye")
SCOPE_LABELS = {
    "intrinsic": "相机内参", "a": "外参方法 A", "b": "外参方法 B",
    "c": "外参方法 C", "hand_eye": "手眼标定",
}
# 各作用域的抽取数据目录。方法 A 沿用历史 data/calib_extract，保证已有抽取数据不丢；
# B/C 用独立子目录；内参取图直接读 bag，抽取目录仅作占位隔离；手眼沿用独立目录。
DATA_DIRS = {
    "intrinsic": os.path.join(DATA_ROOT, "calib_extract_intrinsic"),
    "a": DATA_DIR,
    "b": os.path.join(DATA_ROOT, "calib_extract_b"),
    "c": os.path.join(DATA_ROOT, "calib_extract_c"),
    "hand_eye": HAND_EYE_DATA_DIR,
}
for _d in (CONFIG_DIR, DATA_ROOT, DATA_DIR, IMG_DIR, MARKED_DIR, OUT_DIR,
           HAND_EYE_DATA_DIR, *DATA_DIRS.values()):
    os.makedirs(_d, exist_ok=True)

# ---------- 持久化配置 ----------
# bag 根目录、标定板几何、内参 K/D、人工确认 ROI 都保存在这里。
SETTINGS_JSON = os.path.join(CONFIG_DIR, "settings.json")

# 标定结果的规范路径（其它模块统一从这里读写）
INTRINSICS_JSON = os.path.join(CONFIG_DIR, "intrinsics.json")
CALIB_JSON = os.path.join(CONFIG_DIR, "calibration.json")
CALIB_AUTO_JSON = os.path.join(CONFIG_DIR, "calibration_auto.json")
QUALITY_JSON = os.path.join(CONFIG_DIR, "quality_report.json")  # 标定质量诊断报告


def load_settings():
    try:
        with open(SETTINGS_JSON, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def save_settings(d):
    old = load_settings()
    old.update(d)
    with open(SETTINGS_JSON, "w", encoding="utf-8") as f:
        json.dump(old, f, indent=2, ensure_ascii=False)
    return old


def _default_bag_root():
    """默认 bag 根目录；不存在时扫描 data/ 下第一个含 .db3 的子目录。"""
    if os.path.isdir(BAG_ROOT_DEFAULT):
        return BAG_ROOT_DEFAULT
    for d in sorted(glob.glob(os.path.join(DATA_ROOT, "*"))):
        if os.path.isdir(d) and glob.glob(os.path.join(d, "*", "*.db3")):
            return d
    return BAG_ROOT_DEFAULT


_SETTINGS = load_settings()


def _valid_scope_root(value):
    return value if value and os.path.isdir(value) else None


# 每个作用域独立的 bag 根目录，持久化在 settings.json 的 bag_roots 映射里。
# 迁移：旧版只有顶层 "bag_root"，首次读取时复制给全部作用域，之后互不干扰。
_BAG_ROOTS = {s: _valid_scope_root((_SETTINGS.get("bag_roots") or {}).get(s))
              for s in SCOPES}
_legacy_root = _valid_scope_root(_SETTINGS.get("bag_root"))
for _s in SCOPES:
    if not _BAG_ROOTS[_s]:
        _BAG_ROOTS[_s] = _legacy_root or _default_bag_root()
BAG_ROOTS = _BAG_ROOTS

# 当前活动作用域：BAG_ROOT / DATA_DIR 是它的镜像，供既有下游代码动态读取。
# 默认 a（外参方法 A），与 CLI 历史行为一致；GUI 每个请求按 scope 切换。
ACTIVE_SCOPE = "a"
BAG_ROOT = BAG_ROOTS[ACTIVE_SCOPE]
DATA_DIR = DATA_DIRS[ACTIVE_SCOPE]


def set_active_scope(scope):
    """切换当前作用域，同步 BAG_ROOT/DATA_DIR 镜像。未知 scope 返回 False。"""
    global ACTIVE_SCOPE, BAG_ROOT, DATA_DIR
    if scope not in SCOPES:
        return False
    ACTIVE_SCOPE = scope
    BAG_ROOT = BAG_ROOTS[scope]
    DATA_DIR = DATA_DIRS[scope]
    return True


def scope_paths(scope=None):
    """返回指定（或当前）作用域的 bag_root / data_dir 副本。"""
    s = scope or ACTIVE_SCOPE
    return {"scope": s, "bag_root": BAG_ROOTS[s], "data_dir": DATA_DIRS[s]}


def all_scope_paths():
    """全部作用域路径，供 GUI 一次性加载各自独立的输入状态。"""
    return {s: {"bag_root": BAG_ROOTS[s], "data_dir": DATA_DIRS[s],
                "label": SCOPE_LABELS[s]} for s in SCOPES}


def set_bag_root(path, scope=None):
    """修改某个作用域的 bag 根目录（进程内 + 持久化），返回规范化绝对路径。

    scope=None 时作用于当前活动作用域；保留旧版单参数调用方式。
    """
    global BAG_ROOT
    s = scope or ACTIVE_SCOPE
    if s not in SCOPES:
        raise ValueError(f"未知路径作用域: {s}")
    path = os.path.abspath(os.path.expanduser(str(path)))
    if not os.path.isdir(path):
        raise ValueError(f"bag 根目录不存在: {path}")
    BAG_ROOTS[s] = path
    # 同时写顶层 bag_root 供旧版 CLI/脚本读取（仅作默认，不再驱动多作用域）
    save_settings({"bag_root": path, "bag_roots": BAG_ROOTS})
    if s == ACTIVE_SCOPE:
        BAG_ROOT = path
    return path


# rosbag2 目录名（相对 BAG_ROOT）
BAGS = [
    "rosbag2_2026_11_17-17_28_52",
    "rosbag2_2026_11_17-17_29_48",
    "rosbag2_2026_11_17-17_30_50",
    "rosbag2_2026_11_17-17_32_31",
    "rosbag2_2026_11_17-17_33_33",
]
# 图像/点云话题：GUI「选择 Bag 场景 → 话题确认」人工确认后持久化到 settings.json。
IMG_TOPIC = _SETTINGS.get("img_topic") or "/business_vis_image_raw"
PC_TOPIC = _SETTINGS.get("pc_topic") or "/points2"


def set_topics(img_topic=None, pc_topic=None):
    """持久化人工确认的抽取话题（进程内 + settings.json），重启后仍生效。"""
    global IMG_TOPIC, PC_TOPIC
    if img_topic:
        IMG_TOPIC = str(img_topic).strip()
    if pc_topic:
        PC_TOPIC = str(pc_topic).strip()
    save_settings({"img_topic": IMG_TOPIC, "pc_topic": PC_TOPIC})
    return IMG_TOPIC, PC_TOPIC

# ---------- 手眼标定独立配置（与 settings.json 的相机-雷达话题完全隔离） ----------
# example 是只读模板，hand_eye.json 是人工确认后的覆盖层；话题名允许为占位符。
HAND_EYE_EXAMPLE_JSON = os.path.join(CONFIG_DIR, "hand_eye.example.json")
HAND_EYE_CONFIG_JSON = os.path.join(CONFIG_DIR, "hand_eye.json")


def load_hand_eye_config():
    """读取手眼配置：example 模板 + hand_eye.json 覆盖层。"""
    d = {}
    try:
        with open(HAND_EYE_EXAMPLE_JSON, encoding="utf-8") as f:
            d = json.load(f)
    except Exception:
        pass
    try:
        with open(HAND_EYE_CONFIG_JSON, encoding="utf-8") as f:
            d.update(json.load(f))
    except Exception:
        pass
    return d


def save_hand_eye_config(cfg):
    """保存人工确认的手眼话题与靶标配置到 config/hand_eye.json。"""
    with open(HAND_EYE_CONFIG_JSON, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
    return load_hand_eye_config()

# ---------- 相机内参：唯一来源是 config/intrinsics.json（第①步棋盘格标定结果） ----------
def load_intrinsics():
    """从 config/intrinsics.json 读 K(3x3 list) / D(list) / 图像尺寸。"""
    with open(INTRINSICS_JSON, encoding="utf-8") as f:
        d = json.load(f)
    K = np.asarray(d["K"], float).tolist()
    D = [float(x) for x in d["D"]]
    return K, D, int(d.get("width", 640)), int(d.get("height", 480))


try:
    K_CALIB, D_CALIB, IMAGE_WIDTH, IMAGE_HEIGHT = load_intrinsics()
    _INTRINSICS_SOURCE = "config/intrinsics.json (棋盘格标定)"
except Exception as e:
    raise RuntimeError(
        "缺少相机内参：请先在第①步完成棋盘格标定，生成 "
        f"{INTRINSICS_JSON}（{e}）") from e

# 生效内参：默认取棋盘格标定结果；若 settings.json 存了 GUI 修改后的 K/D，则覆盖。
K_BAG, D_BAG = K_CALIB, D_CALIB
K_USER, D_USER = K_CALIB, D_CALIB
K_SOURCE = _INTRINSICS_SOURCE
_intri = _SETTINGS.get("intrinsics") or {}
if _intri.get("K") and _intri.get("D"):
    K_BAG = _intri["K"]
    D_BAG = _intri["D"]
    K_USER, D_USER = K_BAG, D_BAG
    K_SOURCE = "settings.json (GUI 保存的 K/D)"


def set_intrinsics(K, D):
    """持久化 GUI 编辑的内参 K/D；传 None 则恢复 config/intrinsics.json 默认。"""
    global K_BAG, D_BAG, K_USER, D_USER, K_SOURCE
    if K is None or D is None:
        K_BAG = K_USER = K_CALIB
        D_BAG = D_USER = D_CALIB
        K_SOURCE = _INTRINSICS_SOURCE
        s = load_settings()
        s.pop("intrinsics", None)
        with open(SETTINGS_JSON, "w", encoding="utf-8") as f:
            json.dump(s, f, indent=2, ensure_ascii=False)
    else:
        K_BAG = K_USER = np.asarray(K, float).tolist()
        D_BAG = D_USER = [float(x) for x in D]
        K_SOURCE = "settings.json (GUI 保存的 K/D)"
        save_settings({"intrinsics": {"K": K_BAG, "D": D_BAG}})
    return K_BAG, D_BAG


# ---------- 标定靶标定义（config/targets/*.json） ----------
# 每个靶标一个 JSON，声明类型、特征点局部坐标布局与几何参数。
# active target 由 settings.json 的 "target_id" 选择；未配置时用圆孔板。
TARGETS_DIR = os.path.join(CONFIG_DIR, "targets")
DEFAULT_TARGET_ID = "circle_aruco"


def list_targets():
    """列出 config/targets/ 下所有靶标定义（按 id 排序）。"""
    out = []
    for p in sorted(glob.glob(os.path.join(TARGETS_DIR, "*.json"))):
        try:
            with open(p, encoding="utf-8") as f:
                d = json.load(f)
            out.append(dict(id=d.get("id") or os.path.splitext(os.path.basename(p))[0],
                            name=d.get("name", ""), type=d.get("type", ""),
                            feature_type=d.get("feature_type", ""),
                            file=os.path.basename(p)))
        except Exception:
            continue
    return out


def load_target(target_id=None):
    """读取靶标定义；target_id 为 None 时取 settings 中的活动靶标（动态读取）。"""
    tid = target_id or load_settings().get("target_id") or DEFAULT_TARGET_ID
    path = os.path.join(TARGETS_DIR, f"{tid}.json")
    if not os.path.exists(path):
        raise ValueError(f"未知靶标: {tid}（可用: {[t['id'] for t in list_targets()]}）")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def active_target_id():
    return load_settings().get("target_id") or DEFAULT_TARGET_ID


def set_active_target(target_id, reset_geometry=True):
    """切换活动靶标（进程内 + 持久化）；返回靶标定义。

    geometry 是用户实测值，专属于原靶标。换靶标时默认清除该覆盖，
    让新靶标的默认几何生效；reset_geometry=False 可保留实测值。
    """
    global ACTIVE_TARGET
    t = load_target(target_id)  # 不存在则抛错，避免写入无效 id
    ACTIVE_TARGET = t
    s = load_settings()
    s["target_id"] = t["id"]
    if reset_geometry:
        s.pop("geometry", None)
    with open(SETTINGS_JSON, "w", encoding="utf-8") as f:
        json.dump(s, f, indent=2, ensure_ascii=False)
    # 应用新靶标几何；手调几何已清除时不残留旧值
    apply_geometry(target_geometry(t), persist=False)
    return t


ACTIVE_TARGET = load_target()   # 模块加载时的活动靶标（仅作默认，几何仍由常量决定）

# ---------- 标定板几何（人工实测尺寸） ----------
# 以下常量保持为运行时唯一状态源，下游模块（camera_detect/lidar_detect/...）都读 CFG.*。
# 靶标 JSON 提供默认几何；settings.json 里人工确认的 geometry 若存在则覆盖默认值。
MARKER_SIZE = 0.16          # ArUco 边长
DELTA_WIDTH_QR = 0.55       # 左右 QR 中心距（脚本内部按半距使用）
DELTA_HEIGHT_QR = 0.35
DELTA_WIDTH_CIRC = 0.5      # 左右圆孔中心距
DELTA_HEIGHT_CIRC = 0.39
CIRCLE_RADIUS = 0.12       # 圆孔半径（实测），用于 RANSAC
ARUCO_IDS = [1, 2, 4, 3]    # 与 board_geometry 顺序对应
# 白板物理外边界的"半尺寸"(m)，仅用于 3D 可视化画标定板轮廓，不参与外参求解。
BOARD_HALF_W = 0.70
BOARD_HALF_H = 0.50

# 可持久化的几何字段：常量名 -> settings.json 里的键
GEOMETRY_KEYS = {
    "BOARD_W": ("BOARD_HALF_W", 2.0),   # 全尺寸 -> 半尺寸
    "BOARD_H": ("BOARD_HALF_H", 2.0),
    "MARKER_SIZE": ("MARKER_SIZE", 1.0),
    "DELTA_WIDTH_QR": ("DELTA_WIDTH_QR", 1.0),
    "DELTA_HEIGHT_QR": ("DELTA_HEIGHT_QR", 1.0),
    "DELTA_WIDTH_CIRC": ("DELTA_WIDTH_CIRC", 1.0),
    "DELTA_HEIGHT_CIRC": ("DELTA_HEIGHT_CIRC", 1.0),
    "CIRCLE_RADIUS": ("CIRCLE_RADIUS", 1.0),
    "ARUCO_IDS": ("ARUCO_IDS", 1.0),
}


def apply_geometry(g, persist=False):
    """把几何字段写回模块常量；persist=True 时同步写入 settings.json。"""
    for key, (attr, scale) in GEOMETRY_KEYS.items():
        if key in g and g[key] is not None:
            val = g[key]
            if key == "ARUCO_IDS":
                val = [int(x) for x in val]
            else:
                val = float(val) / scale
            globals()[attr] = val
    if persist:
        cur = (load_settings().get("geometry") or {})
        cur.update({k: v for k, v in g.items() if k in GEOMETRY_KEYS and v is not None})
        save_settings({"geometry": cur})


def geometry_dict():
    """返回前端/API 用的几何全尺寸字典。"""
    return {
        "MARKER_SIZE": MARKER_SIZE,
        "DELTA_WIDTH_QR": DELTA_WIDTH_QR, "DELTA_HEIGHT_QR": DELTA_HEIGHT_QR,
        "DELTA_WIDTH_CIRC": DELTA_WIDTH_CIRC, "DELTA_HEIGHT_CIRC": DELTA_HEIGHT_CIRC,
        "CIRCLE_RADIUS": CIRCLE_RADIUS, "ARUCO_IDS": list(ARUCO_IDS),
        "BOARD_W": round(BOARD_HALF_W * 2, 3),
        "BOARD_H": round(BOARD_HALF_H * 2, 3),
    }


def target_geometry(target=None):
    """从靶标定义提取 geometry_dict() 兼容的全尺寸几何字典。"""
    t = target or ACTIVE_TARGET
    g = dict(t.get("geometry") or {})
    ids = (t.get("layout") or {}).get("aruco_ids")
    if ids is not None:
        g["ARUCO_IDS"] = ids
    return g


# 加载顺序：代码默认 < 活动靶标定义 < settings.json 里人工实测的 geometry。
# 因此当前用户的实测尺寸永远优先，行为与外置靶标前逐点一致。
apply_geometry(target_geometry(), persist=False)
_geom = _SETTINGS.get("geometry") or {}
if _geom:
    apply_geometry(_geom, persist=False)

# ---------- 每场景 ROI (xmin,xmax,ymin,ymax,zmin,zmax) ----------
# 人工在 GUI 确认的 ROI 持久化到 settings.json，重启后自动用于标定。
ROI_DB = _SETTINGS.get("roi_db") or {}


def set_roi_db(d):
    global ROI_DB
    ROI_DB = dict(d or {})
    save_settings({"roi_db": ROI_DB})
    return ROI_DB


# ---------- 方法 B（棋盘格平面标定）独立配置 ----------
# 与方法 A 的配置分开保存：方法 B 用 settings.json 的 "method_b" 区块，
# 方法 A 用顶层的 intrinsics / geometry / roi_db。两者互不覆盖。
# 缺省时方法 B 的 K/D 取 intrinsics.json 的初值（相机内参的物理来源），
# 一旦在 GUI 保存过，就以 method_b 里存的为准，不再随方法 A 的 K/D 改动而变。
def load_method_b_config():
    s = load_settings()
    mb = s.get("method_b") or {}
    try:
        with open(INTRINSICS_JSON, encoding="utf-8") as f:
            meta = json.load(f)
    except Exception:
        meta = {}
    K = mb.get("K") or meta.get("K")
    D = mb.get("D") or meta.get("D")
    return dict(
        K=K, D=D,
        pattern=mb.get("pattern") or meta.get("pattern", [7, 4]),
        square_m=float(mb.get("square_m", meta.get("square_m", 0.08))),
        saved=bool(mb),
    )


def set_method_b_config(cfg):
    """保存方法 B 的 K/D/pattern/square_m 到 settings.json 的 method_b 区块。"""
    cur = load_settings().get("method_b") or {}
    for k in ("K", "D", "pattern", "square_m"):
        if cfg.get(k) is not None:
            cur[k] = cfg[k]
    save_settings({"method_b": cur})
    return load_method_b_config()


# ---------- 方法 C（高反圆环强度检测）独立配置 ----------
# 与方法 A/B 完全分开：settings.json 的 "method_c" 区块保存几何与检测参数。
# 靶标 JSON（targets/high_reflect_ring.json）只作只读默认模板；
# 一旦在 GUI 保存过 method_c，就以这里的覆盖值为准，不污染靶标定义文件。
def load_method_c_config():
    """返回方法 C 的几何 + 检测参数；缺省值来自靶标定义 JSON。"""
    try:
        t = load_target("high_reflect_ring")
    except Exception:
        t = {}
    g = dict(t.get("geometry") or {})
    det = dict(t.get("detection") or {})
    # ArUco IDs 在靶标的 layout 里，合并进 geometry 供 GUI 展示/确认
    ids = (t.get("layout") or {}).get("aruco_ids")
    if ids and "ARUCO_IDS" not in g:
        g["ARUCO_IDS"] = ids
    s = load_settings().get("method_c") or {}
    g.update(s.get("geometry") or {})
    det.update(s.get("detection") or {})
    return dict(geometry=g, detection=det, saved=bool(s),
                geometry_saved=bool(s.get("geometry")),
                detection_saved=bool(s.get("detection")))


def set_method_c_config(cfg):
    """保存方法 C 的 geometry / detection 覆盖到 settings.json 的 method_c。

    两块可单独提交：只传 geometry 时不会改动 detection，反之亦然。
    """
    cur = load_settings().get("method_c") or {}
    for k in ("geometry", "detection"):
        if isinstance(cfg.get(k), dict):
            cur.setdefault(k, {}).update(cfg[k])
    save_settings({"method_c": cur})
    return load_method_c_config()


def reset_method_c_config(section=None):
    """恢复靶标 JSON 默认值。

    section=None 清除整块 method_c；section 为 "geometry"/"detection"
    时只清除对应子块，另一块的人工确认值保持不变（供 GUI 分卡恢复默认）。
    """
    s = load_settings()
    if section in ("geometry", "detection"):
        cur = s.get("method_c") or {}
        cur.pop(section, None)
        if cur:
            s["method_c"] = cur
        else:
            s.pop("method_c", None)
    else:
        s.pop("method_c", None)
    with open(SETTINGS_JSON, "w", encoding="utf-8") as f:
        json.dump(s, f, indent=2, ensure_ascii=False)
    return load_method_c_config()


# ---------- 雷达强度：这台 Livox 的板面高反阈值（auto_roi 用） ----------
INTENSITY_TH = 60
