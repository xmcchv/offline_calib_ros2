"""相机侧：ArUco 检测 -> solvePnP -> 4 个圆孔中心在相机系/图像中的坐标。

默认内参来自第①步标定结果 config/intrinsics.json（带畸变 D 非零）。
solvePnP 与 projectPoints 都接收 D，OpenCV 会自动做 plumb_bob 畸变，
因此圆孔像素坐标 centers_px 是畸变后的真实观测位置。
"""
import cv2
import numpy as np

import config as CFG


def _resolve(name, value):
    """None 表示未显式指定，运行时从 config 读取（GUI 改配置后立即生效）。

    旧的 `from config import X` + `def f(x=X)` 会在 import 时把值固化进函数签名，
    GUI 修改配置后仍用旧值；这里统一改为延迟解析。
    """
    return getattr(CFG, name) if value is None else value


def board_geometry(marker_size=None, dw_qr=None, dh_qr=None,
                   dw_circ=None, dh_circ=None):
    """构造 4 个 marker 的角点以及 4 个圆孔中心（标定板系，z=0）。"""
    marker_size = _resolve("MARKER_SIZE", marker_size)
    dw_qr = _resolve("DELTA_WIDTH_QR", dw_qr)
    dh_qr = _resolve("DELTA_HEIGHT_QR", dh_qr)
    dw_circ = _resolve("DELTA_WIDTH_CIRC", dw_circ)
    dh_circ = _resolve("DELTA_HEIGHT_CIRC", dh_circ)
    corners, circles = [], []
    for i in range(4):
        x_q = -1 if (i % 3) == 0 else 1
        y_q = 1 if i < 2 else -1
        xc, yc = x_q * dw_qr, y_q * dh_qr
        circles.append([x_q * dw_circ / 2.0, y_q * dh_circ / 2.0, 0.0])
        c = []
        for j in range(4):
            x_r = -1 if (j % 3) == 0 else 1
            y_r = 1 if j < 2 else -1
            c.append([xc + x_r * marker_size / 2.0,
                      yc + y_r * marker_size / 2.0, 0.0])
        corners.append(c)
    return (np.array(corners, np.float32),
            np.array(circles, np.float32))


def detect(image_path, K=None, D=None, marker_size=None,
           verbose=False, save_vis=False):
    """返回相机系圆心 centers_cam、像素圆心 centers_px、位姿与内参。"""
    K = _resolve("K_BAG", K)
    D = _resolve("D_BAG", D)
    marker_size = _resolve("MARKER_SIZE", marker_size)
    img = cv2.imread(image_path)
    if img is None:
        return dict(ok=False, reason="cannot read image")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(dictionary, params)
    corners, ids, _ = detector.detectMarkers(gray)

    if verbose:
        print(f"  detected markers: {0 if ids is None else len(ids)} "
              f"ids={None if ids is None else ids.ravel().tolist()}")

    board_corners, circle_centers = board_geometry(marker_size)
    obj_pts, img_pts = [], []
    if ids is not None:
        for bi, bid in enumerate(CFG.ARUCO_IDS):
            hits = np.where(ids.ravel() == bid)[0]
            if len(hits) == 0:
                continue
            obj_pts.append(board_corners[bi].astype(np.float64))
            img_pts.append(corners[hits[0]].reshape(4, 2).astype(np.float64))
    if len(obj_pts) < 2:
        return dict(ok=False, reason="too few markers",
                    ids=None if ids is None else ids.ravel().tolist())

    ok, rvec, tvec = cv2.solvePnP(np.vstack(obj_pts), np.vstack(img_pts),
                                  np.array(K, float), np.array(D, float),
                                  flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return dict(ok=False, reason="solvePnP failed")
    R, _ = cv2.Rodrigues(rvec)

    centers_cam = np.array([(R @ cc.reshape(3, 1) + tvec).ravel()
                            for cc in circle_centers])
    # 圆孔中心在图像中的观测位置（同一 PnP 位姿投影，含畸变）
    px, _ = cv2.projectPoints(circle_centers, rvec, tvec,
                              np.array(K, float), np.array(D, float))
    centers_px = px.reshape(-1, 2)

    if verbose:
        print(f"  tvec: {tvec.ravel().round(4)}")
        print(f"  circle centers (cam): {centers_cam.round(4).tolist()}")
        print(f"  circle centers (px):  {centers_px.round(1).tolist()}")

    if save_vis:
        vis = img.copy()
        cv2.aruco.drawDetectedMarkers(vis, corners, ids)
        for u, v in centers_px:
            cv2.circle(vis, (int(u), int(v)), 6, (0, 255, 0), -1)
        cv2.imwrite(image_path.replace(".png", "_aruco.png"), vis)

    return dict(ok=True, centers_cam=centers_cam, centers_px=centers_px,
                rvec=rvec, tvec=tvec, R=R, img=img,
                K=np.array(K, float), D=np.array(D, float),
                ids=None if ids is None else ids.ravel().tolist(),
                n_markers=len(obj_pts) // 4)


def _order_rms_from_detections(detections, K, D, marker_size,
                               dw_qr, dh_qr):
    """纯计算：枚举每个 detections 中 4 个 ID 的排列并解 PnP 评分。

    detections: list[dict[int, ndarray(4,2)]]，每幅图一组 {marker_id: 4 个角点像素}。
    返回 (order_rms, per_best, all_ids)。拆出此函数是为了让核心算法可脱离图像
    检测单测（合成角点即可验证枚举与评分逻辑）。
    """
    import itertools
    board_corners, _ = board_geometry(marker_size, dw_qr, dh_qr)
    obj = np.vstack([board_corners[i].astype(np.float64) for i in range(4)])
    K = np.asarray(K, float)
    D = np.asarray(D, float)
    order_rms = {}
    per_best = []
    all_ids = set()
    for det in detections:
        ids4 = [int(x) for x in det.keys()]
        if len(ids4) < 4:
            continue
        all_ids.update(ids4)
        best = None
        for order in itertools.permutations(ids4, 4):
            ip = np.vstack([np.asarray(det[b], float).reshape(4, 2)
                            for b in order])
            ok, rvec, tvec = cv2.solvePnP(obj, ip, K, D,
                                          flags=cv2.SOLVEPNP_ITERATIVE)
            if not ok:
                continue
            proj, _ = cv2.projectPoints(obj, rvec, tvec, K, D)
            rms = float(np.sqrt(np.mean((proj.reshape(-1, 2) - ip) ** 2)))
            order_rms.setdefault(order, []).append(rms)
            if best is None or rms < best[1]:
                best = (order, rms)
        if best:
            per_best.append(best)
    return order_rms, per_best, all_ids


def rank_id_orders(detections, K=None, D=None, marker_size=None,
                   dw_qr=None, dh_qr=None):
    """对已检测的角点分组按排列评分，返回最优 ID 顺序与置信度。

    detections: list[dict[int, ndarray(4,2)]]。与 auto_detect_id_order 的
    差异仅在输入是角点而非图像路径，便于单元测试与复用。
    """
    K = _resolve("K_BAG", K)
    D = _resolve("D_BAG", D)
    marker_size = _resolve("MARKER_SIZE", marker_size)
    dw_qr = _resolve("DELTA_WIDTH_QR", dw_qr)
    dh_qr = _resolve("DELTA_HEIGHT_QR", dh_qr)
    order_rms, per_best, all_ids = _order_rms_from_detections(
        detections, K, D, marker_size, dw_qr, dh_qr)
    if not order_rms:
        return {"ok": False, "reason": "未检测到 4 个 ArUco marker",
                "detected_ids": sorted(all_ids) or None,
                "n_images": 0, "per_image": []}
    scored = sorted((float(np.mean(v)), k) for k, v in order_rms.items())
    best_rms, best_order = scored[0]
    second_rms = scored[1][0] if len(scored) > 1 else float("inf")
    confident = bool(best_rms < 1.0 and second_rms > 3.0 * best_rms)
    return {
        "ok": True, "order": list(best_order),
        "rms": round(best_rms, 3),
        "second_rms": round(second_rms, 3) if np.isfinite(second_rms) else None,
        "ratio": round(second_rms / max(best_rms, 1e-6), 2),
        "confident": confident,
        "detected_ids": sorted(all_ids),
        "n_images": len(per_best),
        "per_image": [{"order": list(o), "rms": round(r, 3)}
                      for o, r in per_best],
        "reason": None if confident else
                  "最优 RMS 偏大或区分度不足，请核对内参 K/D 与板子尺寸",
    }


def auto_detect_id_order(image_paths, K=None, D=None, marker_size=None,
                         dw_qr=None, dh_qr=None, verbose=False):
    """从标定板图像自动识别 ArUco ID 在 board_geometry 槽位中的顺序。

    board_geometry 的 4 个槽位（左上、右上、左下、右下）物点固定，但「哪个 ID
    贴在哪个槽位」只有实物设计者知道。本函数枚举检测到的 4 个 ID 的全部 24 种
    排列，对每种排列解 PnP 并计算角点重投影 RMS；正确映射的 RMS 会显著小于
    错误映射（实测 0.33px vs >16px），因此可直接取 RMS 最小的排列。多张图像
    取均值以提高鲁棒性。

    注意：K/D 与板子尺寸（marker_size、dw_qr、dh_qr）必须是实测正确值，
    否则连正确排列的 RMS 也会偏大，识别结果不可信。

    返回 dict：
      ok / order / rms / second_rms / ratio / confident /
      detected_ids / n_images / per_image / reason
    """
    import os
    if isinstance(image_paths, str):
        image_paths = [image_paths]

    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(dictionary, params)

    detections, names = [], []
    for path in image_paths:
        img = cv2.imread(path)
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = detector.detectMarkers(gray)
        if ids is None or len(ids) < 4:
            continue
        ids = ids.ravel()
        # 按面积降序取最大的 4 个，抑制小面积误检
        areas = []
        for c in corners:
            q = c.reshape(4, 2)
            a, b = q[1] - q[0], q[3] - q[0]
            areas.append(abs(float(a[0] * b[1] - a[1] * b[0])))
        keep = np.argsort(areas)[::-1][:4]
        det = {int(ids[i]): corners[i].reshape(4, 2).astype(np.float64)
               for i in keep}
        if len(det) < 4:
            continue
        detections.append(det)
        names.append(os.path.basename(path))

    result = rank_id_orders(detections, K, D, marker_size, dw_qr, dh_qr)
    # 给逐图结果补上图像文件名（rank_id_orders 本身不含名字）
    for name, p in zip(names, result["per_image"]):
        p["image"] = name
    if verbose:
        for p in result["per_image"]:
            print(f"  {p.get('image', '?')}: {tuple(p['order'])} "
                  f"rms={p['rms']:.3f}px")
    return result


if __name__ == "__main__":
    import glob
    np.set_printoptions(suppress=True, precision=4)
    from config import DATA_DIR, BAGS
    for bag in BAGS:
        fs = sorted(x for x in glob.glob(f"{DATA_DIR}/{bag}_img_*.png")
                    if "_aruco" not in x)
        if not fs:
            continue
        print("=====", bag, "=====")
        r = detect(fs[0], verbose=True)
        print("  OK:", r["ok"], r.get("reason", ""))
