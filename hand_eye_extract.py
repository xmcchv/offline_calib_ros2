# -*- coding: utf-8 -*-
"""从 ROS2 rosbag2 (db3) 抽取手眼标定数据：相机图像 + 机器人末端位姿。

数据链路与相机-雷达流水线一致：话题配置 → 人工确认 → 抽取 → 帧配对。
占位话题（/PLACEHOLDER/...）不会被静默兜底，会明确报错要求先填真实话题。

输入话题（见 config/hand_eye.example.json）：
  image_topic : sensor_msgs/msg/Image
  pose_topic  : tf2_msgs/msg/TFMessage（pose_type=tf）
                或 geometry_msgs/msg/PoseStamped（pose_type=pose）
  pose_type   : tf | pose（joint_states 需 FK，暂不支持，会给出明确提示）

输出（config.HAND_EYE_DATA_DIR）：
  <bag>_imgs/            逐帧 PNG（相机侧靶标检测的输入）
  <bag>_hand_eye.npz     imgs / img_idx / poses / img_t / pose_t / dt_ns ...
  <bag>_hand_eye.json    话题、配对统计等元数据

时间戳用 bag 接收时间（与 bag_extract.py 一致），不用消息头：图像与机器人
控制器时钟可能不同源，只有 recorder 接收时钟是统一的。
"""
import json
import os

import numpy as np
from rosbags.rosbag2 import Reader
from rosbags.typesys import Stores, get_typestore

import config as CFG

# 复用相机-雷达流水线已验证的图像解码 / PNG 写入 / bag 话题列表。
from bag_extract import decode_img, write_png, list_bag_topics

TS = get_typestore(Stores.ROS2_HUMBLE)
PLACEHOLDER = "/PLACEHOLDER/"


def is_placeholder(topic):
    """话题名是否为未替换的占位符。"""
    return not topic or PLACEHOLDER in str(topic)


def topic_candidates(topics, kind):
    """按话题名给出候选，供 GUI「话题确认」推荐，不替用户决定。"""
    if kind == "image":
        return [t for t in topics
                if ("image" in t.lower() or "img" in t.lower())
                and not any(x in t.lower()
                            for x in ("compressed", "info", "rect", "thumb"))]
    return [t for t in topics
            if any(x in t.lower() for x in ("tf", "joint", "pose"))]


def _resolve_topic(topics, configured, kind, log_cb=None, allow_auto=False):
    """确定实际话题。占位符或不存在的话题明确报错，不静默改用候选。"""
    configured = str(configured or "")
    if configured in topics:
        return configured, None
    cand = topic_candidates(topics, kind)
    if is_placeholder(configured):
        err = (f"{kind} 话题仍是占位符 {configured}，请先在配置中填真实话题"
               + (f"；本 bag 候选：{cand}" if cand else ""))
    elif allow_auto and len(cand) == 1:
        if log_cb:
            log_cb(f"  {kind} 话题 {configured} 不在 bag 中；自动改用 {cand[0]}")
        return cand[0], None
    elif cand:
        err = f"{kind} 话题 {configured} 不在 bag 中；候选：{cand}，请在手眼「话题确认」中指定"
    else:
        err = f"{kind} 话题 {configured} 不在 bag 中，也未找到候选"
    if log_cb:
        log_cb("  " + err)
    return None, err


def _norm_frame(s):
    return str(s or "").lstrip("/")


def _xyz(v):
    return [float(v.x), float(v.y), float(v.z)]


def transform_from_ros(t, parent, child):
    """ROS Transform → 4×4 T_parent_child（与项目约定一致）。"""
    q = t.rotation
    from scipy.spatial.transform import Rotation
    M = np.eye(4)
    M[:3, :3] = Rotation.from_quat([float(q.x), float(q.y), float(q.z),
                                    float(q.w)]).as_matrix()
    M[:3, 3] = _xyz(t.translation)
    return M, _norm_frame(parent), _norm_frame(child)


def pose_from_tf_message(raw, base_frame, tool_frame):
    """TFMessage 中取 T_base_tool；反向 TF 自动求逆。无匹配返回 None。"""
    m = TS.deserialize_cdr(raw, "tf2_msgs/msg/TFMessage")
    base, tool = _norm_frame(base_frame), _norm_frame(tool_frame)
    for tf in m.transforms:
        parent, child = _norm_frame(tf.header.frame_id), _norm_frame(tf.child_frame_id)
        M, _, _ = transform_from_ros(tf.transform, parent, child)
        if parent == base and child == tool:
            return M
        if parent == tool and child == base:
            return np.linalg.inv(M)
    return None


def pose_from_pose_stamped(raw, base_frame, tool_frame):
    """PoseStamped 中取 T_base_tool（frame_id 为父系）。无匹配返回 None。"""
    m = TS.deserialize_cdr(raw, "geometry_msgs/msg/PoseStamped")
    if _norm_frame(m.header.frame_id) != _norm_frame(base_frame):
        return None
    q = m.pose.orientation
    from scipy.spatial.transform import Rotation
    M = np.eye(4)
    M[:3, :3] = Rotation.from_quat([float(q.x), float(q.y), float(q.z),
                                    float(q.w)]).as_matrix()
    M[:3, 3] = _xyz(m.pose.position)
    return M


def decode_pose(raw, msgtype, pose_type, base_frame, tool_frame):
    """按配置解析一条位姿消息。不支持的 msgtype / pose_type 返回 None。"""
    if pose_type == "tf" and msgtype == "tf2_msgs/msg/TFMessage":
        return pose_from_tf_message(raw, base_frame, tool_frame)
    if pose_type == "pose" and msgtype == "geometry_msgs/msg/PoseStamped":
        return pose_from_pose_stamped(raw, base_frame, tool_frame)
    return None


def pair_poses(img_t, pose_t, tol_ns=200_000_000):
    """以图像帧为基准，按接收时间配最近的机器人位姿。

    纯函数，返回 pose_idx / dt_ns / keep / offset_ns，语义与 bag_extract.pair_frames
    类似，但基准换成图像（每张图需要同一时刻的机器人位姿）。
    """
    img_t = np.asarray(img_t, dtype=np.int64)
    pose_t = np.asarray(pose_t, dtype=np.int64)
    empty = dict(pose_idx=np.zeros(0, np.int64), dt_ns=np.zeros(0, np.int64),
                 keep=np.zeros(0, bool), offset_ns=0)
    if len(img_t) == 0 or len(pose_t) == 0:
        return empty
    order = np.argsort(pose_t, kind="stable")
    sorted_t = pose_t[order]
    pos = np.searchsorted(sorted_t, img_t)
    jm = np.clip(pos - 1, 0, len(order) - 1)
    jp = np.clip(pos, 0, len(order) - 1)
    dm, dp = sorted_t[jm] - img_t, sorted_t[jp] - img_t
    nearest = np.where(np.abs(dm) <= np.abs(dp), jm, jp)
    pose_idx = order[nearest].astype(np.int64)
    dt = pose_t[pose_idx] - img_t
    keep = np.abs(dt) <= int(tol_ns)
    return dict(pose_idx=pose_idx, dt_ns=dt, keep=keep,
                offset_ns=int(np.median(dt[keep])) if keep.any() else 0)


def _say(msg, log_cb=None):
    print(msg, flush=True)
    if log_cb:
        log_cb(msg)


def process_bag(name, bag_root=None, cfg=None, log_cb=None, allow_auto_topic=False):
    """抽取一个 bag 的手眼数据；话题来自配置或显式 cfg，不自动猜错。"""
    cfg = cfg or CFG.load_hand_eye_config()
    root = bag_root or CFG.BAG_ROOT
    path = os.path.join(root, name)
    img_cfg = cfg.get("image_topic")
    pose_cfg = cfg.get("pose_topic")
    pose_type = cfg.get("pose_type", "tf")
    base = cfg.get("base_frame", "base_link")
    tool = cfg.get("tool_frame", "tool0")
    try:
        tol = int(cfg.get("pair_tol_ns", 200_000_000))
    except (TypeError, ValueError):
        tol = 200_000_000

    if pose_type == "joint_states":
        return dict(ok=False, reason="pose_type=joint_states 需要机器人正运动学（URDF/FK），当前未支持；请改用末端 TF（tf）或已解算位姿（pose）")
    _say(f"===== 手眼抽取 {name} (bag_root={root}) =====", log_cb)

    with Reader(path) as r:
        topics = {c.topic: c.msgtype for c in r.connections}
        img_topic, err_i = _resolve_topic(list(topics), img_cfg, "image", log_cb,
                                          allow_auto_topic)
        pose_topic, err_p = _resolve_topic(list(topics), pose_cfg, "pose", log_cb,
                                           allow_auto_topic)
        if err_i or err_p:
            return dict(ok=False, reason="；".join(x for x in (err_i, err_p) if x),
                        img_topic=img_cfg, pose_topic=pose_cfg,
                        img_candidates=topic_candidates(list(topics), "image"),
                        pose_candidates=topic_candidates(list(topics), "pose"))

        imgs, img_t = [], []
        poses, pose_t = [], []
        counts = {}
        for c, t, raw in r.messages():
            counts[c.topic] = counts.get(c.topic, 0) + 1
            if c.topic == img_topic:
                im = decode_img(raw)
                if im is not None:
                    imgs.append(im)
                    img_t.append(int(t))
            elif c.topic == pose_topic:
                T = decode_pose(raw, c.msgtype, pose_type, base, tool)
                if T is not None:
                    poses.append(T)
                    pose_t.append(int(t))

    for topic, cnt in sorted(counts.items()):
        _say(f"  {topic}: {cnt}", log_cb)
    _say(f"  图像 {len(imgs)} 帧 · 末端位姿 {len(poses)} 帧 "
         f"(image={img_topic}, pose={pose_topic}, type={pose_type})", log_cb)
    if not imgs:
        return dict(ok=False, reason=f"图像话题 {img_topic} 无有效帧",
                    img_topic=img_topic, pose_topic=pose_topic)
    if not poses:
        return dict(ok=False,
                    reason=(f"位姿话题 {pose_topic} 未解析出 T_{base}_{tool}；"
                            "检查 pose_type / base_frame / tool_frame 是否正确"),
                    img_topic=img_topic, pose_topic=pose_topic)

    pair = pair_poses(img_t, pose_t, tol)
    keep = pair["keep"]
    idx = np.flatnonzero(keep)
    if len(idx) < 2:
        return dict(ok=False,
                    reason=f"配对后仅 {len(idx)} 帧（需 ≥2），请增大 pair_tol_ns 或检查话题时间戳",
                    img_topic=img_topic, pose_topic=pose_topic,
                    n_images=len(imgs), n_poses=len(poses), n_paired=int(len(idx)))
    _say(f"  配对 {len(idx)}/{len(img_t)} 帧（容差 {tol / 1e9:.3f}s，"
         f"时钟偏移 {pair['offset_ns'] / 1e6:.1f}ms）", log_cb)

    out_dir = CFG.HAND_EYE_DATA_DIR
    os.makedirs(out_dir, exist_ok=True)
    img_dir = os.path.join(out_dir, name + "_imgs")
    os.makedirs(img_dir, exist_ok=True)

    img_stack = np.stack(imgs).astype(np.uint8)
    img_idx = pair["pose_idx"][idx].astype(np.int64)
    pose_stack = np.stack([poses[i] for i in img_idx]).astype(np.float64)
    dt_kept = pair["dt_ns"][idx]
    he_png = []
    for k, i in enumerate(img_idx):
        fn = os.path.join(img_dir, f"{name}_img_{k:04d}.png")
        im = img_stack[i]
        write_png(fn, im, im.shape[1], im.shape[0])
        he_png.append(fn)

    npz_path = os.path.join(out_dir, f"{name}_hand_eye.npz")
    np.savez_compressed(
        npz_path, imgs=img_stack, img_idx=img_idx, poses=pose_stack,
        img_t=np.asarray(img_t, np.int64)[img_idx],
        pose_t=np.asarray(pose_t, np.int64)[img_idx],
        dt_ns=dt_kept, pair_tol_ns=np.int64(tol),
        clock_offset_ns=np.int64(pair["offset_ns"]))
    meta = dict(ok=True, bag=name, img_topic=img_topic, pose_topic=pose_topic,
                pose_type=pose_type, base_frame=base, tool_frame=tool,
                n_images=len(imgs), n_poses=len(poses), n_paired=int(len(idx)),
                pair_tol_ns=tol, clock_offset_ns=int(pair["offset_ns"]),
                dt_median_ns=int(np.median(dt_kept)),
                dt_p95_ns=int(np.percentile(np.abs(dt_kept), 95)),
                npz=npz_path, image_dir=img_dir, n_images_written=len(he_png))
    with open(os.path.join(out_dir, f"{name}_hand_eye.json"), "w",
              encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    _say(f"  -> {npz_path}（{len(idx)} 帧配对，{len(he_png)} 张图像）", log_cb)
    return meta


def list_bags(bag_root=None):
    """列出 bag 根目录下含 metadata.yaml 的目录。"""
    root = bag_root or CFG.BAG_ROOT
    out = []
    if not os.path.isdir(root):
        return out
    for d in sorted(os.listdir(root)):
        p = os.path.join(root, d)
        if os.path.isdir(p) and os.path.exists(os.path.join(p, "metadata.yaml")):
            out.append(d)
    return out


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser(description="从 ROS2 bag 抽取手眼标定数据（图像 + 末端位姿）")
    p.add_argument("--bag", help="bag 目录名（相对 bag_root）")
    p.add_argument("--bag-root", default=None)
    p.add_argument("--list-topics", action="store_true", help="只列出指定 bag 的话题")
    p.add_argument("--image-topic", default=None)
    p.add_argument("--pose-topic", default=None)
    p.add_argument("--pose-type", default=None, choices=["tf", "pose", "joint_states"])
    p.add_argument("--base-frame", default=None)
    p.add_argument("--tool-frame", default=None)
    p.add_argument("--pair-tol-ns", type=int, default=None)
    args = p.parse_args(argv)

    cfg = CFG.load_hand_eye_config()
    for k in ("image_topic", "pose_topic", "pose_type", "base_frame",
              "tool_frame", "pair_tol_ns"):
        v = getattr(args, k)
        if v is not None:
            cfg[k] = v
    if args.list_topics:
        if not args.bag:
            p.error("--list-topics 需要 --bag")
        for t in list_bag_topics(args.bag, args.bag_root):
            print(f"{t['topic']}\t{t['type']}\t{t['count']}")
        return 0
    if not args.bag:
        p.error("需要 --bag（或用 --list-topics 查看话题）")
    res = process_bag(args.bag, args.bag_root, cfg)
    if not res.get("ok"):
        print("[hand_eye_extract] 失败: " + str(res.get("reason")))
        return 1
    print(f"[hand_eye_extract] 完成: {res['n_paired']} 帧 -> {res['npz']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
