"""棋盘格相机内参标定（张氏标定法），供 calib_gui 流水线第 ① 步调用。

输入两种来源：
  1) rosbag2 目录（可多个）：读 IMG_TOPIC 的图像帧（用 bag 接收时钟，均匀抽样）；
     bag 根目录可运行时配置（config.BAG_ROOT / settings.json / GUI），不写死路径；
  2) 图片文件夹：glob 常见图片格式（png/jpg/jpeg/bmp/tif）。

输出（output/intrinsics.json）：
  K(3x3) / D(5,) / width / height / rms / per_frame / source，
  K、D 直接可作为第 ② 步外参标定的 intrinsics_override 使用。

设计要点：
  - 用 findChessboardCorners + cornerSubPix 亚像素角点；
  - 视角多样性筛选（包围盒尺寸 + 棋盘倾角），避免"全是同一姿态"导致畸变不可观测；
  - 支持进度回调 progress_cb(msg)，由 GUI 异步任务显示日志；
  - 可独立运行：python chessboard_calib.py --folder calib_imgs。
"""
import glob
import json
import math
import os

import cv2
import numpy as np

import config as CFG

# 棋盘格内角点数（OpenCV 惯例：黑白格相交的"内部"角点数量，不是方格数）
DEFAULT_PATTERN = (7, 4)      # (cols, rows) —— 与 scripts/collect_calib_img.py 一致
DEFAULT_SQUARE_M = 0.08       # 方格边长 (m)
DEFAULT_MAX_IMAGES = 40       # 最多用多少张参与标定
MIN_VIEWS = 4                 # 至少多少张成功检测才尝试标定

# 自动剔除质量差图像（auto_select=True）的调参：
#   每轮用当前子集标定，剔除「重投影误差 > AUTO_ERR_FACTOR×中位数 且 > AUTO_MIN_ERR_PX」的最差一张，
#   重标定；取全程 RMS 最小的子集作为结果。保底保留 AUTO_MIN_KEEP_FRAC 比例，避免为刷低 RMS 过拟合。
AUTO_MIN_KEEP_FRAC = 0.5      # 至少保留一半候选图
AUTO_ERR_FACTOR = 2.0         # 误差超过中位数 2 倍视为离群
AUTO_MIN_ERR_PX = 1.5         # 且绝对误差超过 1.5px 才剔除（防止在正常图上过度剔除）
AUTO_MAX_ITERS = 20           # 最多迭代轮数

OUT_JSON = CFG.INTRINSICS_JSON
PREVIEW_DIR = os.path.join(CFG.OUT_DIR, "intrinsic_preview")
IMG_EXTS = ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff")


def _cb(progress_cb, msg):
    if progress_cb:
        try:
            progress_cb(str(msg))
        except Exception:
            pass


# ---------------------------------------------------------------- 图像加载
def load_from_folder(folder, max_images=DEFAULT_MAX_IMAGES, progress_cb=None):
    """从图片文件夹加载，返回 [(name, bgr_uint8), ...]。按文件名排序后均匀抽样。"""
    if not folder or not os.path.isdir(folder):
        raise ValueError(f"图片文件夹不存在: {folder}")
    files = []
    for ext in IMG_EXTS:
        files.extend(glob.glob(os.path.join(folder, ext)))
        files.extend(glob.glob(os.path.join(folder, ext.upper())))
    files = sorted(set(files))
    if not files:
        raise ValueError(f"文件夹下没有图片: {folder}")
    _cb(progress_cb, f"文件夹 {folder}: 找到 {len(files)} 张图片")
    return _read_and_sample(files, max_images, progress_cb)


def _bag_dir(bag, bag_root=None):
    """解析单个 bag 目录：bag 可为相对 BAG_ROOT 的名字，或直接是绝对路径。"""
    root = bag_root or CFG.BAG_ROOT
    if os.path.isabs(bag) and os.path.isdir(bag):
        return bag
    return os.path.join(root, bag)


def load_from_bag(bag, max_images=DEFAULT_MAX_IMAGES, progress_cb=None,
                  bag_root=None):
    """从 rosbag2 读取 IMG_TOPIC 图像帧，均匀抽样，返回 [(name, bgr_uint8), ...]。"""
    from rosbags.rosbag2 import Reader
    from bag_extract import decode_img  # 复用同一解码器，保证与抽取链路一致

    path = _bag_dir(bag, bag_root)
    if not os.path.isdir(path):
        raise ValueError(f"bag 目录不存在: {path}")
    imgs = []
    with Reader(path) as r:
        n_msg = 0
        # rosbags 新版 messages() 只接受 Connection 对象，不能传话题字符串
        conns = [c for c in r.connections if c.topic == CFG.IMG_TOPIC]
        for conn, _t, raw in r.messages(conns):
            rgb = decode_img(raw)
            if rgb is not None:
                imgs.append(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            n_msg += 1
    _cb(progress_cb, f"bag {bag}: 图像话题 {n_msg} 条，解码 {len(imgs)} 帧")
    if not imgs:
        raise ValueError("bag 中未解码出图像（话题名或编码不匹配）")
    # bag 帧数很大时先粗抽样到 4×max，再做视角筛选
    if len(imgs) > max_images * 4:
        idx = np.linspace(0, len(imgs) - 1, max_images * 4).astype(int)
        imgs = [imgs[i] for i in idx]
    return [(f"{bag}_f{i:04d}", im) for i, im in enumerate(imgs)]


def load_from_bags(bags, max_images=DEFAULT_MAX_IMAGES, progress_cb=None,
                   bag_root=None):
    """从多个 rosbag2 读取图像并合并，返回 [(name, bgr_uint8), ...]。

    每个 bag 按自身帧数比例分配粗抽样预算（至少 16 帧），再合并；
    棋盘角点检测阶段会在 calibrate() 里按 max_images 上限统一封顶。
    name 带 bag 名前缀，避免跨包重名。
    """
    bags = [b for b in bags if b]
    if not bags:
        raise ValueError("未选择任何 bag")
    # 先打开每个 bag 统计可解码帧数，按比例分配预算
    from rosbags.rosbag2 import Reader
    from bag_extract import decode_img

    per_bag_imgs = []
    for b in bags:
        path = _bag_dir(b, bag_root)
        if not os.path.isdir(path):
            raise ValueError(f"bag 目录不存在: {path}")
        imgs = []
        with Reader(path) as r:
            conns = [c for c in r.connections if c.topic == CFG.IMG_TOPIC]
            for _conn, _t, raw in r.messages(conns):
                rgb = decode_img(raw)
                if rgb is not None:
                    imgs.append(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        _cb(progress_cb, f"bag {b}: 解码 {len(imgs)} 帧")
        per_bag_imgs.append((b, imgs))

    total = sum(len(im) for _, im in per_bag_imgs)
    if total == 0:
        raise ValueError("所选 bag 中均未解码出图像（话题名或编码不匹配）")

    budget = max_images * 4  # 粗抽样总预算，后续 calibrate 按 max_images 封顶
    nonempty = [(b, im) for b, im in per_bag_imgs if im]
    n_bags = len(nonempty)
    # 先给每个 bag 保底 16 帧（或它自带的全部帧），剩余预算再按帧数比例分配，
    # 保证小 bag 不被丢弃、总数不超预算。
    base = [min(len(im), 16) for _, im in nonempty]
    remain = max(0, budget - sum(base))
    extra_total = sum(len(im) - b0 for (_, im), b0 in zip(nonempty, base))
    quota = []
    for (_, im), b0 in zip(nonempty, base):
        extra = int(round(remain * (len(im) - b0) / extra_total)) if extra_total else 0
        quota.append(min(len(im), b0 + extra))

    out = []
    for (b, imgs), n_keep in zip(nonempty, quota):
        n = len(imgs)
        n_keep = min(n_keep, n)
        if n_keep < n:
            idx = np.linspace(0, n - 1, n_keep).astype(int)
            imgs = [imgs[i] for i in idx]
        out.extend((f"{b}_f{i:04d}", im) for i, im in enumerate(imgs))
    _cb(progress_cb, f"多 bag 合并: {n_bags} 个 bag，共 {len(out)} 帧参与标定（预算 {budget}）")
    return out


def _read_and_sample(files, max_images, progress_cb):
    imgs = []
    for f in files:
        im = cv2.imread(f)
        if im is not None:
            imgs.append((os.path.splitext(os.path.basename(f))[0], im))
    if not imgs:
        raise ValueError("图片全部解码失败")
    if len(imgs) > max_images:
        idx = np.linspace(0, len(imgs) - 1, max_images).astype(int)
        imgs = [imgs[i] for i in idx]
        _cb(progress_cb, f"均匀抽样到 {len(imgs)} 张参与标定")
    return imgs


# ---------------------------------------------------------------- 角点检测
def _board_object_points(pattern, square_m):
    cols, rows = int(pattern[0]), int(pattern[1])
    objp = np.zeros((cols * rows, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * float(square_m)
    return objp


def detect_board_pose(image_path, K, D, pattern=DEFAULT_PATTERN, square_m=DEFAULT_SQUARE_M):
    """对外参场景的一张图检测棋盘格角点 + solvePnP，返回 board 在相机系的位姿。

    这是棋盘格「平面约束外参标定」的图像侧：board 平面在相机系里
    法向 n_cam = R[:,2]，平面上一点 p_cam = t（board 原点），供平面配准用。
    K/D 必须是畸变内参（与内参标定的 solvePnP 一致）。返回 dict(ok,...)。
    """
    img = cv2.imread(image_path) if isinstance(image_path, str) else image_path
    if img is None:
        return dict(ok=False, reason=f"图像读取失败: {image_path}")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    cols, rows = int(pattern[0]), int(pattern[1])
    ok, corners = cv2.findChessboardCorners(
        gray, (cols, rows),
        cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE +
        cv2.CALIB_CB_FAST_CHECK)
    if not ok:
        return dict(ok=False, reason="未检测到棋盘格角点")
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
    objp = _board_object_points((cols, rows), square_m)
    K = np.asarray(K, float)
    D = np.asarray(D, float).reshape(-1, 1)
    ok2, rvec, tvec = cv2.solvePnP(objp, corners, K, D,
                                   flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok2:
        return dict(ok=False, reason="solvePnP 失败")
    R, _ = cv2.Rodrigues(rvec)
    t = np.asarray(tvec, float).ravel()
    # 重投影误差（px），用于质量筛选
    proj, _ = cv2.projectPoints(objp, rvec, tvec, K, D)
    err = float(np.sqrt(np.mean((proj.reshape(-1, 2) - corners.reshape(-1, 2)) ** 2)))
    # board 平面：法向取 +Z 列（朝向由 solvePnP 决定，平面配准里统一翻正）
    n_cam = np.asarray(R[:, 2], float).ravel()
    return dict(ok=True, image=os.path.basename(str(image_path)),
                R=R.tolist(), t=t.tolist(),
                n_cam=n_cam.tolist(), p_cam=t.tolist(),
                corners=corners.reshape(-1, 2).round(2).tolist(),
                err_px=err, width=int(img.shape[1]), height=int(img.shape[0]))


def _chess_pose(corners):
    """用角点包围盒的长宽比与对角线倾角估计棋盘姿态，供多样性筛选。"""
    p = corners.reshape(-1, 2)
    rect = cv2.minAreaRect(p.astype(np.float32))
    (_, _), (w, h), ang = rect
    if w < 1e-3 or h < 1e-3:
        return 0.0, 0.0
    aspect = max(w, h) / min(w, h)
    return aspect, float(ang)


def calibrate(images, pattern=DEFAULT_PATTERN, square_m=DEFAULT_SQUARE_M,
              progress_cb=None, min_views=MIN_VIEWS, max_images=DEFAULT_MAX_IMAGES,
              auto_select=False, min_err_px=None):
    """张氏标定。images=[(name,bgr),...]。返回 dict（含 ok）。

    auto_select=True 时启用质量筛选：全量标定 → 按每帧重投影误差迭代剔除离群帧
    → 取 RMS 最小的子集（保底保留 AUTO_MIN_KEEP_FRAC）。结果额外含
    auto_selected / n_candidates / n_rejected / rejected / history。
    min_err_px：剔除的绝对误差下限，None 时用 AUTO_MIN_ERR_PX（1.5px）。
    调小会更激进地剔除——RMS 更低但可能过拟合，内参未必更准。
    """
    cols, rows = int(pattern[0]), int(pattern[1])
    if cols < 3 or rows < 3:
        raise ValueError(f"棋盘格内角点(col,row)至少为 3x3，当前 {pattern}")
    objp = _board_object_points((cols, rows), square_m)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-4)
    flags = (cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
             + cv2.CALIB_CB_FAST_CHECK)

    objpoints, imgpoints, detected = [], [], []
    size = None
    for i, (name, im) in enumerate(images):
        gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        if size is None:
            size = (gray.shape[1], gray.shape[0])
        elif size != (gray.shape[1], gray.shape[0]):
            continue  # 跳过分辨率不一致的帧
        ok, corners = cv2.findChessboardCorners(gray, (cols, rows), flags)
        if not ok:
            continue
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        objpoints.append(objp.copy())
        imgpoints.append(corners)
        detected.append((name, im.copy(), corners.copy()))
        _cb(progress_cb, f"  角点检测 {i+1}/{len(images)}: {name} ✓")
        if len(objpoints) >= max_images:
            break

    if len(objpoints) < min_views:
        return dict(ok=False,
                    reason=f"仅 {len(objpoints)} 张检测到完整 {cols}x{rows} 棋盘格，至少需要 {min_views} 张",
                    n_detected=len(objpoints), n_input=len(images), pattern=[cols, rows],
                    detected=detected)

    _cb(progress_cb, f"检测到 {len(objpoints)} 张有效棋盘格，开始标定（图像 {size[0]}x{size[1]}）…")

    def _fit(keep):
        """对指定索引子集标定，返回 rms/K/D/rvecs/tvecs/每帧误差。"""
        ops = [objpoints[i] for i in keep]
        ips = [imgpoints[i] for i in keep]
        try:
            rms, K, D, rvecs, tvecs = cv2.calibrateCamera(ops, ips, size, None, None)
        except cv2.error as e:
            _cb(progress_cb, f"  calibrateCamera 失败: {e}")
            return None
        if not np.isfinite(rms) or rms <= 0:
            return None
        errs = []
        for op, ip, rv, tv in zip(ops, ips, rvecs, tvecs):
            proj, _ = cv2.projectPoints(op, rv, tv, K, D)
            errs.append(float(np.mean(np.linalg.norm(
                proj.reshape(-1, 2) - ip.reshape(-1, 2), axis=1))))
        return dict(rms=float(rms), K=K, D=D, rvecs=rvecs, tvecs=tvecs, errs=errs)

    abs_thresh = AUTO_MIN_ERR_PX if min_err_px is None else max(0.0, float(min_err_px))
    auto_info = {}
    if auto_select and len(objpoints) > min_views:
        # 迭代剔除离群帧：每轮去掉误差显著高于中位数的「最差一张」，重标定；
        # 全程记录 RMS，最终取 RMS 最小的子集（而非最后一轮，避免过拟合）。
        n_all = len(objpoints)
        keep = list(range(n_all))
        min_keep = max(min_views, int(math.ceil(n_all * AUTO_MIN_KEEP_FRAC)))
        best = None
        history = []
        removed = []   # (原始索引, 该帧误差)
        for it in range(AUTO_MAX_ITERS):
            fit = _fit(keep)
            if fit is None:
                break
            rms = fit["rms"]
            history.append(dict(round=it + 1, n_used=len(keep), rms=round(rms, 4)))
            if best is None or rms < best["rms"] - 1e-6:
                best = dict(rms=rms, fit=fit, keep=keep[:])
            _cb(progress_cb, f"  自动筛选第 {it+1} 轮: 用 {len(keep)} 张, RMS={rms:.3f}px")
            if len(keep) <= min_keep:
                _cb(progress_cb, f"  已达保底保留数 {min_keep} 张，停止筛选")
                break
            errs = np.asarray(fit["errs"])
            med = float(np.median(errs))
            thresh = max(med * AUTO_ERR_FACTOR, abs_thresh)
            bad = [j for j, e in enumerate(errs) if e > thresh]
            if not bad:
                _cb(progress_cb, "  无明显离群帧，停止筛选")
                break
            worst = max(bad, key=lambda j: errs[j])
            removed.append((keep[worst], float(errs[worst])))
            keep.pop(worst)

        if best is None:
            return dict(ok=False, reason="自动筛选中所有迭代均未收敛", detected=detected)
        fit, keep = best["fit"], best["keep"]
        kept_set = set(keep)
        rejected_final = [(i, e) for i, e in removed if i not in kept_set]
        auto_info = dict(
            auto_selected=True,
            n_candidates=n_all,
            n_rejected=len(rejected_final),
            rejected=[dict(name=detected[i][0], err_px=round(e, 3))
                      for i, e in rejected_final],
            history=history,
        )
        _cb(progress_cb, f"自动筛选完成: 候选 {n_all} 张 → 保留 {len(keep)} 张，"
                         f"剔除 {len(rejected_final)} 张，最优 RMS={fit['rms']:.3f}px")
    else:
        fit = _fit(list(range(len(objpoints))))
        if fit is None:
            return dict(ok=False, reason="calibrateCamera 未收敛", detected=detected)
        keep = list(range(len(objpoints)))

    rms = fit["rms"]
    per_frame = [round(fit["errs"][j], 3) for j in range(len(keep))]
    angles = [float(np.linalg.norm(rv)) for rv in fit["rvecs"]]
    pose_spread = float(np.std(angles)) if len(angles) > 1 else 0.0
    used_detected = [detected[i] for i in keep]

    _cb(progress_cb, f"标定完成: RMS={rms:.3f}px, K_fx={fit['K'][0,0]:.2f}, "
                     f"D={np.asarray(fit['D']).ravel().round(4).tolist()}")
    return dict(
        ok=True,
        K=np.asarray(fit["K"], float).round(6).tolist(),
        D=np.asarray(fit["D"], float).ravel().round(8).tolist(),
        width=int(size[0]), height=int(size[1]),
        rms=round(float(rms), 4),
        n_used=len(keep), n_input=len(images),
        per_frame=per_frame,
        pose_spread=round(pose_spread, 4),
        pattern=[cols, rows], square_m=float(square_m),
        detected=used_detected,
        **auto_info,
    )


# ---------------------------------------------------------------- 结果持久化 / 预览
def _json_ready(result):
    r = {k: v for k, v in result.items() if k != "detected"}
    r.setdefault("source", "")
    r["algorithm"] = "opencv-calibrateCamera (zhang)"
    return r


def save_result(result):
    os.makedirs(CFG.OUT_DIR, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(_json_ready(result), f, indent=2, ensure_ascii=False)
    return OUT_JSON


def load_result():
    if not os.path.exists(OUT_JSON):
        return None
    try:
        with open(OUT_JSON, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def save_previews(result, limit=8):
    """为角点检测成功的帧生成标注预览，返回可访问的文件名列表。"""
    os.makedirs(PREVIEW_DIR, exist_ok=True)
    detected = result.get("detected", [])
    errs = result.get("per_frame", [])
    cols, rows = result.get("pattern", DEFAULT_PATTERN)
    names = []
    for i, (name, im, corners) in enumerate(detected[:limit]):
        vis = im.copy()
        cv2.drawChessboardCorners(vis, (cols, rows), corners, True)
        tag = f"{name}  err={errs[i] if i < len(errs) else '-'}px"
        cv2.putText(vis, tag, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
        fn = f"preview_{i:02d}.jpg"
        cv2.imwrite(os.path.join(PREVIEW_DIR, fn), vis, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        names.append(fn)
    return names


def list_sources(bag_root=None):
    """列出可用的标定图像来源：bag 目录 + 含图片的文件夹。

    bag_root 指定时临时覆盖 CFG.BAG_ROOT（用于 GUI 运行时切换 bag 根目录）。
    """
    root = bag_root or CFG.BAG_ROOT
    bags = sorted(os.path.basename(os.path.dirname(p))
                  for p in glob.glob(os.path.join(root, "*", "*.db3")))
    folders = []
    candidates = [CFG.IMG_DIR, CFG.MARKED_DIR, CFG.DATA_DIR]
    for d in candidates:
        if os.path.isdir(d):
            n = sum(len(glob.glob(os.path.join(d, e))) for e in IMG_EXTS)
            folders.append(dict(path=d, name=os.path.basename(d), n_images=n))
    return dict(bags=bags, folders=folders, bag_root=root,
                default_pattern=list(DEFAULT_PATTERN),
                default_square_m=DEFAULT_SQUARE_M)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="棋盘格相机内参标定")
    ap.add_argument("--folder", help="图片文件夹（与 --bag 二选一）")
    ap.add_argument("--bag", nargs="+", help="rosbag2 目录名（可多个，相对 --bag-root 或绝对路径）")
    ap.add_argument("--bag-root", help="bag 加载根目录（默认取 config.BAG_ROOT，可用环境变量/持久化配置覆盖）")
    ap.add_argument("--cols", type=int, default=DEFAULT_PATTERN[0])
    ap.add_argument("--rows", type=int, default=DEFAULT_PATTERN[1])
    ap.add_argument("--square", type=float, default=DEFAULT_SQUARE_M)
    ap.add_argument("--max-images", type=int, default=DEFAULT_MAX_IMAGES)
    ap.add_argument("--auto-select", action="store_true",
                    help="按重投影误差自动剔除质量差图像，取 RMS 最小子集")
    a = ap.parse_args()
    if not a.folder and not a.bag:
        ap.error("请指定 --folder 或 --bag")

    if a.bag_root:
        root = CFG.set_bag_root(a.bag_root)
    else:
        root = CFG.BAG_ROOT

    def log(m):
        print(m)

    pool = max(a.max_images * 4, 120) if a.auto_select else a.max_images
    if a.folder:
        images = load_from_folder(a.folder, pool, log)
        src = a.folder
    elif len(a.bag) == 1:
        images = load_from_bag(a.bag[0], pool, log, bag_root=root)
        src = a.bag[0]
    else:
        images = load_from_bags(a.bag, pool, log, bag_root=root)
        src = " + ".join(a.bag)
    res = calibrate(images, (a.cols, a.rows), a.square, log,
                    auto_select=a.auto_select)
    if not res["ok"]:
        print("标定失败:", res["reason"])
        raise SystemExit(1)
    res["source"] = src
    if res.get("auto_selected"):
        print(f"自动筛选: 候选 {res['n_candidates']} 张 → 保留 {res['n_used']} 张，"
              f"剔除 {res['n_rejected']} 张")
        for x in res["rejected"]:
            print(f"  剔除 {x['name']}: {x['err_px']}px")
    p = save_result(res)
    save_previews(res)
    print(f"结果已保存: {p}")
    print(f"K={res['K']}")
    print(f"D={res['D']}  RMS={res['rms']}px")
