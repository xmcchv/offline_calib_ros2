"""校验一：重投影误差（像素/毫米）与 2D 图像叠加。

与 ROS1 版差异：投影函数 project() 支持 plumb_bob 畸变（D 非零），
雷达圆心投到图像时与相机侧 projectPoints 用同一套 K/D，才能正确比较。
"""
import glob
import json
import os

import cv2
import numpy as np

import config as CFG
from config import OUT_DIR, CALIB_JSON, IMAGE_WIDTH, IMAGE_HEIGHT
from calibrate import run as calibrate_run


def load_result():
    path = CALIB_JSON
    if not os.path.exists(path):
        print("calibration.json 不存在，先运行标定...")
        calibrate_run(verbose=False)
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def distort(x, y, D):
    """对归一化像平面坐标 (x,y) 施加 plumb_bob 畸变，返回畸变后 (xd,yd)。"""
    if D is None or len(D) < 5 or not np.any(np.abs(D) > 1e-12):
        return x, y
    k1, k2, p1, p2 = D[0], D[1], D[2], D[3]
    k3 = D[4] if len(D) > 4 else 0.0
    r2 = x * x + y * y
    r4 = r2 * r2
    r6 = r4 * r2
    radial = 1.0 + k1 * r2 + k2 * r4 + k3 * r6
    xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
    yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
    return xd, yd


def project_cam(c, K, D=None):
    """相机系点 (N,3) -> 像素 uv（含畸变）。"""
    c = np.asarray(c, float)
    z = c[:, 2]
    ok = z > 1e-6
    x = np.full(len(c), np.nan)
    y = np.full(len(c), np.nan)
    x[ok] = c[ok, 0] / z[ok]
    y[ok] = c[ok, 1] / z[ok]
    xd, yd = distort(x, y, D)
    u = K[0][0] * xd + K[0][2]
    v = K[1][1] * yd + K[1][2]
    return u, v


def project(pts, T, K, D=None):
    """点 (N,3) 雷达系 -> 像素 uv 与相机系深度 z（含畸变）。"""
    h = np.hstack([pts, np.ones((len(pts), 1))])
    c = (np.asarray(T) @ h.T).T[:, :3]
    u, v = project_cam(c, K, D)
    return u, v, c[:, 2]


def evaluate(result=None, verbose=True):
    """返回每个场景的重投影误差字典。"""
    if result is None:
        result = load_result()
    T = np.array(result["T_cam_lidar"])
    K = np.array(result["K"])
    D = np.array(result.get("D", [0, 0, 0, 0, 0]))
    evals = []
    for sc in result["scenes"]:
        lid = np.array(sc["lidar"])
        cam = np.array(sc["camera"])
        cam_px = np.array(sc["camera_px"])
        u, v, _ = project(lid, T, K, D)
        err_px = np.sqrt((u - cam_px[:, 0]) ** 2 + (v - cam_px[:, 1]) ** 2)
        h = np.hstack([lid, np.ones((4, 1))])
        cam_from_lidar = (T @ h.T).T[:, :3]
        err3 = np.linalg.norm(cam_from_lidar - cam, axis=1)
        item = dict(bag=sc["bag"], err_px=err_px, rms_px=float(np.sqrt(np.mean(err_px**2))),
                    err3_mm=err3 * 1000, rms3_mm=float(np.sqrt(np.mean(err3**2)) * 1000),
                    cam_px=cam_px, proj_px=np.column_stack([u, v]),
                    lidar=lid, camera=cam, roi=sc.get("roi"))
        evals.append(item)
        if verbose:
            print(f"--- {sc['bag']} ---")
            print(f"  像素误差 (px): {err_px.round(2).tolist()}  RMS={item['rms_px']:.2f}")
            print(f"  3D 误差 (mm):  {(err3 * 1000).round(2).tolist()}  RMS={item['rms3_mm']:.2f}")
    if verbose and evals:
        all_px = np.concatenate([e["err_px"] for e in evals])
        all3 = np.concatenate([e["err3_mm"] for e in evals])
        print(f"\n总体: 像素 RMS={np.sqrt(np.mean(all_px**2)):.2f} px, "
              f"3D RMS={np.sqrt(np.mean(all3**2)):.2f} mm")
    return evals


def image_for(bag):
    fs = sorted(f for f in glob.glob(f"{CFG.DATA_DIR}/{bag}_img_*.png")
                if "_aruco" not in f)
    return fs[0] if fs else None


def draw_overlay(item, T, K, D, cloud_path, out_path):
    """把标定板附近的高反点云投影到原图，并标注圆心重投影误差。

    选点范围不用硬编码坐标：旧版 `x>1 & r<8` 会把板面(x≈0)整块排除、只剩墙点。
    现在优先用该场景确认的 ROI 框选板面高反点；无 ROI 时用雷达圆心包围盒外扩；
    两者都取不到才退回全场高反点。着色沿用原方式：按相机深度 z 映射
    （近蓝远红、G=128），不透明覆盖到原图上。
    """
    import config as CFG
    img = cv2.imread(image_for(item["bag"]))
    if img is None:
        return 0
    H, W = img.shape[:2]
    a = np.load(cloud_path)
    pts = a[:, :3].astype(float)
    it = a[:, 3]
    th = getattr(CFG, "INTENSITY_TH", 60)

    # ---- 1) 选点：板面 ROI 高反点 ----
    roi = item.get("roi")
    if roi and len(roi) == 6:
        x0, x1, y0, y1, z0, z1 = [float(v) for v in roi]
        pad = 0.15
        sel = ((pts[:, 0] >= x0 - pad) & (pts[:, 0] <= x1 + pad) &
               (pts[:, 1] >= y0 - pad) & (pts[:, 1] <= y1 + pad) &
               (pts[:, 2] >= z0 - pad) & (pts[:, 2] <= z1 + pad) &
               (it > th))
        source = "roi"
    else:
        lid = np.asarray(item.get("lidar"), float)
        if lid is not None and len(lid):
            lo, hi = lid.min(0), lid.max(0)
            pad = np.array([0.5, 0.5, 0.5])
            sel = (np.all(pts >= lo - pad, axis=1) &
                   np.all(pts <= hi + pad, axis=1) & (it > th))
            source = "centers"
        else:
            sel = (it > th * 1.5) & (np.linalg.norm(pts, axis=1) < 8)
            source = "global-hi"
    p, iv = pts[sel], it[sel]

    u, v, z = project(p, T, K, D)
    ok = (np.isfinite(u) & np.isfinite(v) & (z > 0) &
          (u >= 0) & (u < W) & (v >= 0) & (v < H))
    uu, vv = u[ok].astype(int), v[ok].astype(int)
    zz = z[ok]

    # ---- 2) 着色：原方式——按相机深度 z 映射（近蓝远红，G=128），不透明覆盖 ----
    d = np.clip((zz - 1.0) / 2.0, 0, 1)
    col = np.zeros((len(d), 3), np.uint8)
    col[:, 2] = (255 * (1 - d)).astype(np.uint8)   # B: 近蓝
    col[:, 0] = (255 * d).astype(np.uint8)         # R: 远红
    col[:, 1] = 128
    img[vv, uu] = col

    # ---- 圆心标注：绿圈=相机检测圆心，洋红叉=雷达经外参投影，黄线=误差 ----
    for cp, pp in zip(item["cam_px"], item["proj_px"]):
        cx, cy = int(cp[0]), int(cp[1])
        px, py = int(pp[0]), int(pp[1])
        cv2.circle(img, (cx, cy), 8, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.drawMarker(img, (px, py), (255, 0, 255), cv2.MARKER_CROSS, 12, 2)
        cv2.line(img, (cx, cy), (px, py), (0, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(img, f"{item['bag'][-14:]}  RMS={item['rms_px']:.2f}px / {item['rms3_mm']:.1f}mm",
                (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(img, "board hi-refl pts (%s) | green=cam center  magenta=lidar proj" % source,
                (12, H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    cv2.imwrite(out_path, img)
    return len(uu)


def main():
    result = load_result()
    evals = evaluate(result)
    T = np.array(result["T_cam_lidar"])
    K = np.array(result["K"])
    D = np.array(result.get("D", [0, 0, 0, 0, 0]))
    for item in evals:
        cp = f"{CFG.DATA_DIR}/{item['bag']}_cloud.npy"
        op = os.path.join(OUT_DIR, f"overlay_{item['bag']}.png")
        n = draw_overlay(item, T, K, D, cp, op)
        print(f"Saved {op} ({n} points projected)")


if __name__ == "__main__":
    main()
