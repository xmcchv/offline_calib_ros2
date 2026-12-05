# -*- coding: utf-8 -*-
"""流水线第①步：棋盘格相机内参标定的 API。"""
import os
import threading

from flask import Blueprint, jsonify, request, send_from_directory

import chessboard_calib as CB
import config as CFG
from .state import CB_JOB, _apply_config

bp = Blueprint("intrinsic", __name__)


@bp.route("/api/calib_sources")
def api_calib_sources():
    """列出内参标定的可用输入源（bag 目录 / 图片文件夹）与默认棋盘格参数。

    内参固定使用 intrinsic 作用域自己的 bag 根目录，不受外参方法 A/B/C 改动影响。
    ?bag_root=<绝对路径> 可临时覆盖（不传则用 intrinsic 作用域配置）。
    """
    try:
        bag_root = request.args.get("bag_root") or CFG.BAG_ROOTS["intrinsic"]
        return jsonify(CB.list_sources(bag_root=bag_root))
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@bp.route("/api/intrinsic_calibrate", methods=["POST"])
def api_intrinsic_calibrate():
    """异步启动棋盘格标定。

    body:
      source:  'bag' | 'folder'
      paths:   [bag1, bag2, ...]  (source='bag' 时，多选多个 bag 的图像合并)
      path:    单个 bag 名或图片文件夹路径（兼容旧版单值；bag 模式下也可与 paths 共存）
      bag_root: 可选，运行时 bag 根目录（会同步到全局配置）
      cols/rows/square_m/max_images/auto_select/auto_err_px: 棋盘格参数
    """
    data = request.get_json(force=True)
    if CB_JOB["running"]:
        return jsonify({"ok": False, "error": "内参标定任务正在运行"}), 409
    CB_JOB.update(running=True, log=[], result=None, done=False, error=None)
    t = threading.Thread(target=_intrinsic_worker, args=(data,), daemon=True)
    t.start()
    return jsonify({"ok": True})


def _intrinsic_worker(data):
    def cb(msg):
        CB_JOB["log"].append(str(msg))
        if len(CB_JOB["log"]) > 400:
            CB_JOB["log"] = CB_JOB["log"][-400:]
    try:
        src = data.get("source", "folder")
        path = data.get("path", "")
        # 内参只使用 intrinsic 作用域自己的 bag 根目录，与外参 A/B/C 完全隔离
        bag_root = data.get("bag_root") or None
        if bag_root:
            root = CFG.set_bag_root(bag_root, scope="intrinsic")
            cb(f"内参 bag 根目录: {root}")
        else:
            root = CFG.BAG_ROOTS["intrinsic"]
        cols = int(data.get("cols", CB.DEFAULT_PATTERN[0]))
        rows = int(data.get("rows", CB.DEFAULT_PATTERN[1]))
        square = float(data.get("square_m", CB.DEFAULT_SQUARE_M))
        max_images = int(data.get("max_images", CB.DEFAULT_MAX_IMAGES))
        auto_select = bool(data.get("auto_select", False))
        try:
            auto_err_px = float(data.get("auto_err_px", CB.AUTO_MIN_ERR_PX))
        except (TypeError, ValueError):
            auto_err_px = CB.AUTO_MIN_ERR_PX
        # 自动模式下不按 max_images 提前截断候选，交给误差筛选决定用多少张
        pool = max(max_images * 4, 120) if auto_select else max_images
        cb("开始棋盘格内参标定…" + ("（自动剔除质量差图像）" if auto_select else ""))
        if src == "bag":
            # 支持多选：paths 数组优先，兼容旧版单值 path
            paths = data.get("paths") or []
            if isinstance(paths, str):
                paths = [paths]
            if not paths and path:
                paths = [path]
            if not paths:
                raise ValueError("请至少选择一个 bag")
            if len(paths) == 1:
                images = CB.load_from_bag(paths[0], pool, cb, bag_root=root)
            else:
                images = CB.load_from_bags(paths, pool, cb, bag_root=root)
            src_label = " + ".join(paths)
            cb(f"图像来源: {len(paths)} 个 bag → {src_label}")
        else:
            images = CB.load_from_folder(path, pool, cb)
            src_label = path
        result = CB.calibrate(images, (cols, rows), square, cb,
                              auto_select=auto_select, min_err_px=auto_err_px)
        if not result["ok"]:
            CB_JOB["error"] = result["reason"]
            cb("✗ 标定失败: " + result["reason"])
            return
        result["source"] = src_label
        CB.save_result(result)
        previews = CB.save_previews(result)
        result["previews"] = previews
        # 关键：CB.calibrate 的原始 result 含 detected（每帧图像/角点的 ndarray），
        # 直接放进会被 jsonify 的 CB_JOB 会导致 /api/intrinsic_status 500。
        # 用 _json_ready 剔除 detected 后再存，保证 job 状态全程 JSON 可序列化。
        CB_JOB["result"] = CB._json_ready(result)
        cb("✓ 标定完成，结果已保存 config/intrinsics.json；可在第②步“应用内参”")
    except Exception as e:
        import traceback
        CB_JOB["error"] = str(e)
        cb("ERROR: " + str(e))
        cb(traceback.format_exc())
    finally:
        CB_JOB["running"] = False
        CB_JOB["done"] = True


@bp.route("/api/intrinsic_status")
def api_intrinsic_status():
    # 只返回前端轮询需要的字段（log/running/done/error），并确保全部 JSON 可序列化。
    # 不直接 jsonify 整个 CB_JOB：其 result 字段即使在 worker 里已 _json_ready，
    # 也避免未来塞入任何 ndarray 时再次触发 500。完整结果走 /api/intrinsic_result。
    return jsonify({
        "running": bool(CB_JOB["running"]),
        "done": bool(CB_JOB["done"]),
        "error": CB_JOB["error"],
        "log": CB_JOB["log"],
        "has_result": CB_JOB["result"] is not None,
    })


@bp.route("/api/intrinsic_result")
def api_intrinsic_result():
    """返回已保存的内参标定结果（重启后仍可读）。"""
    r = CB.load_result()
    if r is None:
        return jsonify(None)
    # 附带预览图清单
    r = dict(r)
    if os.path.isdir(CB.PREVIEW_DIR):
        r["previews"] = sorted(x for x in os.listdir(CB.PREVIEW_DIR)
                               if x.lower().endswith((".jpg", ".png")))
    return jsonify(r)


@bp.route("/api/intrinsic_preview/<fn>")
def api_intrinsic_preview(fn):
    # 限制为预览目录内的文件名，防目录穿越
    if not os.path.isdir(CB.PREVIEW_DIR) or fn not in os.listdir(CB.PREVIEW_DIR):
        return "", 404
    return send_from_directory(CB.PREVIEW_DIR, fn)


@bp.route("/api/intrinsic_apply", methods=["POST"])
def api_intrinsic_apply():
    """把内参标定结果应用为当前外参标定内参（写回 config 并持久化到 settings.json）。"""
    r = CB.load_result()
    if not r or not r.get("K"):
        return jsonify({"ok": False, "error": "尚无内参标定结果"}), 400
    K, D = r["K"], r.get("D", [0, 0, 0, 0, 0])
    _apply_config({"K_BAG": K, "D_BAG": D})
    CFG.set_intrinsics(K, D)   # 持久化，重启后自动加载
    return jsonify({"ok": True, "K": K, "D": D})
