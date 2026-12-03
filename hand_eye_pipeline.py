# -*- coding: utf-8 -*-
"""手眼标定流水线：从已抽取的真实 bag 数据检测靶方位姿 → 解 AX=XB。

输入是 hand_eye_extract.process_bag() 产生的 <bag>_hand_eye.npz 与逐帧 PNG；
相机侧复用 chessboard_calib.detect_board_pose / camera_detect.detect（只依赖
图像 + 内参，与相机-雷达流水线的内参来源一致）。结果写到独立的
config/hand_eye_result.json，不碰 calibration.json。
"""
import json
import os
import time

import numpy as np
from scipy.spatial.transform import Rotation

import config as CFG
from hand_eye import (FORM_SEMANTICS, T_from_Rt, rotation_geodesic_deg,
                      solve_hand_eye)

RESULT_JSON = os.path.join(CFG.CONFIG_DIR, "hand_eye_result.json")


def _say(msg, log_cb=None):
    print(msg, flush=True)
    if log_cb:
        log_cb(msg)


def _motion(T1, T2):
    """两个位姿之间的平移距离(m)与旋转角(deg)，用于剔除静止帧。"""
    dt = float(np.linalg.norm(np.asarray(T2)[:3, 3] - np.asarray(T1)[:3, 3]))
    dr = rotation_geodesic_deg(np.asarray(T1)[:3, :3], np.asarray(T2)[:3, :3])
    return dt, dr


def detect_camera_poses(bag, cfg=None, log_cb=None, max_images=None):
    """逐帧做相机侧靶标检测，返回与机器人位姿配对的 T_cam_target 序列。"""
    cfg = cfg or CFG.load_hand_eye_config()
    npz_path = os.path.join(CFG.HAND_EYE_DATA_DIR, f"{bag}_hand_eye.npz")
    if not os.path.exists(npz_path):
        return dict(ok=False, reason=f"未找到抽取数据 {npz_path}，请先执行抽取")
    d = np.load(npz_path, allow_pickle=False)
    imgs = d["img_idx"]
    robot = d["poses"]
    img_dir = os.path.join(CFG.HAND_EYE_DATA_DIR, bag + "_imgs")

    target_type = cfg.get("target_type", "chessboard")
    pattern = cfg.get("pattern", [7, 4])
    square = float(cfg.get("square_m", 0.08))
    marker_size = float(cfg.get("marker_size", square))
    K, D = CFG.K_BAG, CFG.D_BAG
    _say(f"相机侧检测: target={target_type}, pattern={pattern}, square={square}m, "
         f"images={len(imgs)}", log_cb)

    camera, robot_kept, errs, kept_idx = [], [], [], []
    n = len(imgs) if max_images is None else min(len(imgs), int(max_images))
    for k in range(n):
        path = os.path.join(img_dir, f"{bag}_img_{k:04d}.png")
        if not os.path.exists(path):
            _say(f"  帧 {k}: 图像文件缺失 {path}", log_cb)
            continue
        try:
            if target_type == "aruco":
                from camera_detect import detect as detect_aruco
                r = detect_aruco(path, K=K, D=D, marker_size=marker_size)
                R, t = r.get("R"), r.get("tvec")
            else:
                from chessboard_calib import detect_board_pose
                r = detect_board_pose(path, K, D, tuple(pattern), square)
                R, t = r.get("R"), r.get("t")
        except Exception as e:
            r = dict(ok=False, reason=str(e))
            R = t = None
        if not r.get("ok") or R is None or t is None:
            _say(f"  帧 {k}: 检测失败（{r.get('reason', '未知原因')}）", log_cb)
            continue
        camera.append(T_from_Rt(R, t))
        robot_kept.append(robot[k])
        errs.append(float(r.get("err_px", 0.0) or 0.0))
        kept_idx.append(k)

    if len(camera) < 3:
        return dict(ok=False,
                    reason=f"仅 {len(camera)} 帧检测成功（求解至少需要 3 帧：2 组相对运动），"
                           "请检查靶标类型/方格尺寸/内参，或增加采集视角",
                    n_frames=int(len(imgs)), n_detected=len(camera))
    _say(f"  检测成功 {len(camera)}/{n} 帧，重投影误差中位 "
         f"{np.median(errs):.3f}px", log_cb)
    return dict(ok=True, bag=bag, target_type=target_type,
                robot_poses=np.stack(robot_kept).tolist(),
                camera_poses=np.stack(camera).tolist(),
                n_frames=int(len(imgs)), n_detected=len(camera),
                frame_indices=[int(x) for x in kept_idx],
                err_px=[float(x) for x in errs],
                err_px_median=float(np.median(errs)),
                npz=npz_path)


def solve_from_bag(bag, form="eye_in_hand", cfg=None, log_cb=None, refine=True):
    """真实 bag 数据 → 相机侧检测 → AX=XB 求解 → 独立结果文件。"""
    cfg = cfg or CFG.load_hand_eye_config()
    if form not in FORM_SEMANTICS:
        return dict(ok=False, reason="form 必须是 eye_in_hand 或 eye_to_hand")
    det = detect_camera_poses(bag, cfg, log_cb)
    if not det.get("ok"):
        return det

    robot = np.asarray(det["robot_poses"], float)
    camera = np.asarray(det["camera_poses"], float)
    min_motion = float(cfg.get("min_motion", 0) or 0)
    if min_motion > 0:
        keep = [0]
        for i in range(1, len(robot)):
            dt, dr = _motion(robot[keep[-1]], robot[i])
            if dt >= min_motion or dr >= min_motion * 10:
                keep.append(i)
        robot, camera = robot[keep], camera[keep]
        _say(f"  静止帧剔除(min_motion={min_motion}): 保留 {len(keep)}/{det['n_detected']} 帧",
             log_cb)
        if len(robot) < 3:
            return dict(ok=False,
                        reason=f"运动筛选后仅 {len(robot)} 帧，需 ≥3；请降低 min_motion 或重采",
                        n_detected=det["n_detected"])

    _say(f"求解 {form}: {len(robot)} 个位姿，目标 {FORM_SEMANTICS[form]}", log_cb)
    res = solve_hand_eye(robot.tolist(), camera.tolist(), form, refine=refine)
    res.update(ok=True, experimental=True, bag=bag,
               target_type=det["target_type"], n_detected=det["n_detected"],
               n_frames=det["n_frames"],
               err_px_median=det["err_px_median"],
               frame_indices=det["frame_indices"])
    with open(RESULT_JSON, "w", encoding="utf-8") as f:
        json.dump(dict(result=res, saved_at=time.strftime("%Y-%m-%d %H:%M:%S")),
                  f, indent=2, ensure_ascii=False)
    _say(f"  -> {RESULT_JSON}", log_cb)
    return res


def load_result():
    """读取最近一次手眼求解结果（不存在返回 ok=False）。"""
    if not os.path.exists(RESULT_JSON):
        return dict(ok=False, reason="尚无手眼标定结果")
    try:
        with open(RESULT_JSON, encoding="utf-8") as f:
            d = json.load(f)
        return dict(ok=True, **d)
    except Exception as e:
        return dict(ok=False, reason=f"读取结果失败: {e}")
