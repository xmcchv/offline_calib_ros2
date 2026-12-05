"""从 ROS2 rosbag2 (db3) 抽取图像帧、累计点云与【帧同步配对数据】。

用法：
    python bag_extract.py

输出（DATA_DIR 下）：
  · <bag>_img_*.png      5 张抽查图像（供标定/自动配置用，文件名不变）
  · <bag>_cloud.npy      整包累计点云（供标定用，文件名不变）
        列顺序：x, y, z, intensity, line
  · <bag>_frames.npz     【新增】逐帧数据 + 帧同步配对，供 calib_gui 的彩色点云可视化
      键：
        pts      (N,5) float32   所有已配对点云帧拼接，列同上
        offsets  (F+1,) int64    第 i 帧点云 = pts[offsets[i]:offsets[i+1]]
        img_idx  (F,)   int64    第 i 帧点云对应的图像帧索引（指向 imgs）
        imgs     (M,H,W,3) uint8 全部图像帧（RGB）
        pc_t     (F,)   int64    点云帧 bag 接收时间(ns)
        img_t    (M,)   int64    图像帧 bag 接收时间(ns)
        dt_ns    (F,)   int64    配对时间差(ns)

配对用 bag 的【接收时间戳】而非消息头：本数据集图像与点云的 header.stamp
时钟不同源（实测相差约 3.45 小时），只有 recorder 的接收时钟是统一的。
以点云帧为基准，每帧配接收时间最近的图像，超过 PAIR_TOL_NS 的帧丢弃。
"""
import os
import struct
import zlib
from collections import Counter

import numpy as np
from rosbags.rosbag2 import Reader
from rosbags.typesys import Stores, get_typestore

import config as CFG
from config import BAGS

# DATA_DIR 必须是动态读取：GUI 按 scope 切换当前抽取目录（方法 A/B/C 各自独立），
# 静态 from import 会锁定模块加载时的路径，导致切方法后仍写回旧目录。
def _out_dir():
    return CFG.DATA_DIR

# 帧同步配对容差：点云帧与其最近图像帧的接收时间差上限。
# 实测本数据集 per-frame 差中位 0.05s、p95 0.11s，0.15s 覆盖全部有效帧。
PAIR_TOL_NS = int(0.15 * 1e9)
# 异常帧剔除的 MAD 倍数：dt 中位数 + K×MAD 作为动态上限，且不超过 PAIR_TOL_NS。
# 设为 None 可关闭动态剔除，退化为原来的固定阈值行为。
PAIR_ROBUST_K = 4.0

TS = get_typestore(Stores.ROS2_HUMBLE)


def pair_frames(pc_t, img_t, tol_ns=PAIR_TOL_NS, robust_k=PAIR_ROBUST_K):
    """以点云帧为基准，按接收时间配对图像帧并剔除异常帧。

    纯函数，便于单元测试；不修改输入数组。返回字段：
      img_idx        (F,) int64   每帧点云配对到的图像索引
      dt_ns          (F,) int64   有符号时间差 (img_t - pc_t)，未配对的帧为 0
      keep           (F,) bool    最终保留的帧
      offset_ns      int          系统时钟偏移（保留帧 dt 的中位数）
      dynamic_tol_ns int          动态剔除上限
      median_abs_ns  int          固定阈值内帧的 |dt| 中位数
      mad_ns         int          1.4826 × MAD(|dt|)
      n_hard_drop    int          超过固定阈值的帧数
      n_robust_drop  int          固定阈值内被动态剔除的帧数
    """
    pc_t = np.asarray(pc_t, dtype=np.int64)
    img_t = np.asarray(img_t, dtype=np.int64)
    n = len(pc_t)
    empty = dict(img_idx=np.zeros(0, np.int64), dt_ns=np.zeros(0, np.int64),
                 keep=np.zeros(0, bool), offset_ns=0, dynamic_tol_ns=int(tol_ns),
                 median_abs_ns=0, mad_ns=0, n_hard_drop=0, n_robust_drop=0)
    if n == 0 or len(img_t) == 0:
        return empty

    order = np.argsort(img_t, kind="stable")
    img_sorted = img_t[order]
    pos = np.searchsorted(img_sorted, pc_t)
    jm = np.clip(pos - 1, 0, len(order) - 1)
    jp = np.clip(pos, 0, len(order) - 1)
    # 用有符号 dt 选最近帧；偶数等距时偏向后一帧（与原实现一致）。
    dm = img_sorted[jm] - pc_t
    dp = img_sorted[jp] - pc_t
    nearest = np.where(np.abs(dm) <= np.abs(dp), jm, jp)
    img_idx = order[nearest].astype(np.int64)
    dt = img_t[img_idx] - pc_t
    dt_abs = np.abs(dt)

    hard = dt_abs <= int(tol_ns)
    n_hard = int((~hard).sum())
    median_abs = float(np.median(dt_abs[hard])) if hard.any() else 0.0
    dev = np.abs(dt_abs[hard] - median_abs) if hard.any() else np.zeros(0)
    mad = float(1.4826 * np.median(dev)) if dev.size else 0.0

    dynamic = int(tol_ns)
    n_robust = 0
    keep = hard.copy()
    if robust_k is not None and hard.sum() >= 5 and mad > 0:
        dynamic = int(min(max(median_abs + float(robust_k) * mad, 0), int(tol_ns)))
        robust_keep = dt_abs <= dynamic
        n_robust = int((hard & ~robust_keep).sum())
        keep = hard & robust_keep

    offset = int(np.median(dt[keep])) if keep.any() else 0
    return dict(img_idx=img_idx, dt_ns=dt, keep=keep, offset_ns=offset,
                dynamic_tol_ns=dynamic, median_abs_ns=int(median_abs),
                mad_ns=int(mad), n_hard_drop=n_hard, n_robust_drop=n_robust)
for _d in CFG.DATA_DIRS.values():
    os.makedirs(_d, exist_ok=True)


def _say(msg, log_cb=None):
    """同时输出到终端与 GUI 日志（GUI 调用时传入 log_cb）。"""
    print(msg, flush=True)
    if log_cb:
        log_cb(msg)


def topic_candidates(topics, kind):
    """按话题名筛出可能的图像/点云话题（不含类型判断，只是候选）。

    图像：名字含 image/img，且不含 compressed/info/rect/thumb；
    点云：名字含 points/cloud。供 GUI「话题确认」给出推荐，不替用户做决定。
    """
    if kind == "image":
        return [t for t in topics if ("image" in t.lower() or "img" in t.lower())
                and not any(x in t.lower() for x in ("compressed", "info", "rect", "thumb"))]
    return [t for t in topics if "points" in t.lower() or "cloud" in t.lower()]


def list_bag_topics(name, bag_root=None):
    """只读 bag .metadata，列出话题/类型/消息数，不做全量遍历。

    返回 [{'topic':..., 'type':..., 'count':...}, ...]。
    """
    path = os.path.join(bag_root or CFG.BAG_ROOT, name)
    with Reader(path) as r:
        return [dict(topic=c.topic, type=c.msgtype,
                     count=int(getattr(c, "msgcount", 0) or 0))
                for c in r.connections]


def _resolve_topic(topics, configured, kind, log_cb=None, allow_auto=False):
    """确定实际使用的话题。

    GUI 抽取时 allow_auto=False：配置话题不在 bag 中只给候选并报错，
    要求用户在「选择 Bag 场景 → 话题确认」里人工确认，不再静默改用别的话题。
    命令行批处理 allow_auto=True 时保留唯一候选自动兜底。
    返回 (实际话题 或 None, 错误信息 或 None)。
    """
    if configured in topics:
        return configured, None
    cand = topic_candidates(topics, kind)
    if allow_auto and len(cand) == 1:
        _say(f"  {kind} topic 配置为 {configured}，本 bag 中不存在；自动改用 {cand[0]}", log_cb)
        return cand[0], None
    if cand:
        err = f"{kind} 话题 {configured} 不在 bag 中；候选 {cand}，请在 GUI「话题确认」中指定"
    else:
        err = f"{kind} 话题 {configured} 不在 bag 中，也未找到候选，请在 GUI「话题确认」中指定"
    _say("  " + err, log_cb)
    return None, err


def write_png(path, rgb, width, height):
    """仅用 zlib 写 RGB uint8 PNG，不依赖 Pillow。"""
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(height))

    def chunk(typ, data):
        return (struct.pack(">I", len(data)) + typ + data
                + struct.pack(">I", zlib.crc32(typ + data) & 0xffffffff))

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
                + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def decode_pc(raw_bytes):
    """解码 ROS2 PointCloud2(CDR)，按 point_step 跨步读取字段。"""
    m = TS.deserialize_cdr(raw_bytes, "sensor_msgs/msg/PointCloud2")
    h, w = m.height, m.width
    fields = {f.name: (f.offset, f.datatype) for f in m.fields}
    buf = bytes(m.data)
    n = h * w
    ps = m.point_step

    def get(name):
        off, dt = fields[name]
        if dt == 7:
            return np.ndarray((n,), "<f4", buf, offset=off, strides=(ps,)).copy()
        if dt == 6:
            return np.ndarray((n,), "<u4", buf, offset=off, strides=(ps,)).copy()
        if dt == 2:
            return np.ndarray((n,), np.uint8, buf, offset=off, strides=(ps,)).copy()
        raise ValueError((name, dt))

    x, y, z = get("x"), get("y"), get("z")
    inten = get("intensity") if "intensity" in fields else np.zeros(n, np.float32)
    line = get("line") if "line" in fields else np.zeros(n, np.uint8)
    valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(z) & np.isfinite(inten)
    r = np.sqrt(x[valid] ** 2 + y[valid] ** 2 + z[valid] ** 2)
    keep = (r > 0.3) & (r < 50.0)
    return np.column_stack([x[valid][keep], y[valid][keep], z[valid][keep],
                            inten[valid][keep], line[valid][keep].astype(np.float32)])


def decode_img(raw_bytes):
    """解码 ROS2 Image(CDR) 为 RGB uint8 HxWx3。"""
    m = TS.deserialize_cdr(raw_bytes, "sensor_msgs/msg/Image")
    h, w, enc, step = m.height, m.width, m.encoding, m.step
    data = np.frombuffer(bytes(m.data), dtype=np.uint8)
    if enc == "rgb8":
        return data.reshape(h, step)[:, :w * 3].reshape(h, w, 3).copy()
    if enc == "bgr8":
        return data.reshape(h, step)[:, :w * 3].reshape(h, w, 3)[:, :, ::-1].copy()
    if enc == "mono8":
        return np.repeat(data.reshape(h, step)[:, :w][:, :, None], 3, axis=2)
    return None


def process_bag(name, bag_root=None, img_topic=None, pc_topic=None, log_cb=None,
                allow_auto_topic=False):
    # bag_root / 话题可由 GUI 人工确认后传入；未传时用 config 当前值。
    # 默认不静默改用其它话题，避免抽错图像/点云却以为是配置的话题。
    root = bag_root or CFG.BAG_ROOT
    img_cfg = img_topic or CFG.IMG_TOPIC
    pc_cfg = pc_topic or CFG.PC_TOPIC
    path = os.path.join(root, name)
    _say(f"===== {name} (bag_root={root}) =====", log_cb)

    # 一次遍历同时收集：图像(带接收时间) + 每帧点云(带接收时间)。
    # 注意 t 是 bag 的接收时间戳(ns)，是图像/点云唯一同源的时钟。
    imgs, img_t = [], []          # (H,W,3) uint8, 接收时间 ns
    pcs, pc_t = [], []            # (Ni,5) float32, 接收时间 ns
    counts = Counter()
    with Reader(path) as r:
        topics = {c.topic for c in r.connections}
        img_topic, err_i = _resolve_topic(topics, img_cfg, "image", log_cb, allow_auto_topic)
        pc_topic, err_p = _resolve_topic(topics, pc_cfg, "cloud", log_cb, allow_auto_topic)
        if err_i or err_p:
            return dict(ok=False, reason="；".join(x for x in (err_i, err_p) if x),
                        img_topic=img_cfg, pc_topic=pc_cfg,
                        img_candidates=topic_candidates(topics, "image"),
                        pc_candidates=topic_candidates(topics, "cloud"))
        for c, t, raw in r.messages():
            counts[c.topic] += 1
            if c.topic == img_topic:
                im = decode_img(raw)
                if im is not None:
                    imgs.append(im)
                    img_t.append(int(t))
            elif c.topic == pc_topic:
                pcs.append(decode_pc(raw))
                pc_t.append(int(t))
    for topic, cnt in sorted(counts.items()):
        _say(f"  {topic}: {cnt}", log_cb)
    _say(f"  images decoded: {len(imgs)}  pointcloud frames: {len(pcs)}", log_cb)

    if not imgs or not pcs:
        reason = []
        if not imgs:
            reason.append(f"图像({img_topic})无有效帧")
        if not pcs:
            reason.append(f"点云({pc_topic})无有效帧")
        msg = "  ERROR: " + "，".join(reason) + "，跳过"
        _say(msg, log_cb)
        return dict(ok=False, reason="；".join(reason), img_topic=img_topic,
                    pc_topic=pc_topic, n_images=len(imgs), n_cloud=len(pcs))

    img_t = np.asarray(img_t, np.int64)
    pc_t = np.asarray(pc_t, np.int64)

    # ---- 保留原输出：5 张抽查图（标定用，文件名不变）----
    idxs = sorted({0, len(imgs) // 4, len(imgs) // 2,
                   3 * len(imgs) // 4, len(imgs) - 1})
    for j in idxs:
        fn = os.path.join(_out_dir(), f"{name}_img_{j:04d}.png")
        write_png(fn, imgs[j], imgs[j].shape[1], imgs[j].shape[0])

    # ---- 保留原输出：整包累计点云（标定用，文件名不变）----
    acc = np.concatenate(pcs, axis=0)
    fp = os.path.join(_out_dir(), f"{name}_cloud.npy")
    np.save(fp, acc)
    _say(f"    cloud.npy: {len(acc)} pts, "
         f"intensity p50={np.percentile(acc[:, 3], 50):.1f} "
         f"p95={np.percentile(acc[:, 3], 95):.1f}", log_cb)

    # ---- 帧同步配对数据 ----
    # 固定阈值做硬上限，再按 dt 分布剔除异常帧；时钟偏移写进 npz 供可视化诊断。
    pair = pair_frames(pc_t, img_t)
    keep = pair["keep"]
    kept_idx = np.flatnonzero(keep)
    paired_img_idx = pair["img_idx"][kept_idx]
    dt_kept = np.abs(pair["dt_ns"][kept_idx])
    if pair["n_hard_drop"]:
        _say(f"  frame pair: dropped {pair['n_hard_drop']}/{len(pc_t)} clouds "
             f"(dt > {PAIR_TOL_NS / 1e9:.2f}s)", log_cb)
    if pair["n_robust_drop"]:
        _say(f"  frame pair: dropped {pair['n_robust_drop']} outlier frames "
             f"(dynamic tol {pair['dynamic_tol_ns'] / 1e9:.3f}s)", log_cb)
    n_paired = 0
    if len(kept_idx):
        pts = np.concatenate([pcs[i] for i in kept_idx], axis=0).astype(np.float32)
        offsets = np.zeros(len(kept_idx) + 1, np.int64)
        offsets[1:] = np.cumsum([len(pcs[i]) for i in kept_idx])

        # 图像栈：全部图像帧堆成 (M,H,W,3) uint8
        img_stack = np.stack(imgs, axis=0).astype(np.uint8)

        fp2 = os.path.join(_out_dir(), f"{name}_frames.npz")
        np.savez_compressed(
            fp2, pts=pts, offsets=offsets, img_idx=paired_img_idx,
            imgs=img_stack, pc_t=pc_t[kept_idx], img_t=img_t[paired_img_idx],
            dt_ns=dt_kept,
            pair_tol_ns=np.int64(PAIR_TOL_NS),
            dynamic_tol_ns=np.int64(pair["dynamic_tol_ns"]),
            clock_offset_ns=np.int64(pair["offset_ns"]),
            median_abs_ns=np.int64(pair["median_abs_ns"]),
            mad_ns=np.int64(pair["mad_ns"]))
        n_paired = len(kept_idx)
        _say(f"    frames.npz: {n_paired} paired frames, {len(pts)} pts, "
             f"{len(imgs)} images  -> {fp2}", log_cb)
        _say(f"    pair dt(ns): median={int(np.median(dt_kept))} "
             f"p95={int(np.percentile(dt_kept, 95))} "
             f"offset={pair['offset_ns']}", log_cb)
    else:
        _say(f"  WARNING: 没有帧落在 {PAIR_TOL_NS / 1e9:.2f}s 配对容差内，"
             "未生成 frames.npz", log_cb)

    return dict(ok=True, reason="", img_topic=img_topic, pc_topic=pc_topic,
                n_images=len(imgs), n_cloud=len(pcs), n_paired=n_paired,
                n_points=int(len(acc)), pair_offset_ns=pair["offset_ns"],
                n_pair_hard_drop=pair["n_hard_drop"],
                n_pair_robust_drop=pair["n_robust_drop"])


if __name__ == "__main__":
    # 命令行批处理没有 GUI 可确认话题，保留唯一候选自动兜底（日志会明确写出）。
    for b in BAGS:
        process_bag(b, allow_auto_topic=True)
