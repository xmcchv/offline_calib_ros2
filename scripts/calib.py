import os
import sys
import json
import cv2
import numpy as np
import glob

# 从 scripts/ 直接运行时，让项目根目录也可导入（config）
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config as CFG

# ========= 这里改成你的参数 =========
PATTERN_SIZE = (7,4)    # 内角点
SQUARE_SIZE = 0.08      # m
img_dir = os.path.join(CFG.IMG_DIR, "*.png")
# ===================================

objp = np.zeros((np.prod(PATTERN_SIZE),3), np.float32)
objp[:,:2] = np.mgrid[0:PATTERN_SIZE[0],0:PATTERN_SIZE[1]].T.reshape(-1,2) * SQUARE_SIZE

obj_points = []
img_points = []
img_files = glob.glob(img_dir)

for f in img_files:
    img = cv2.imread(f)
    gray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    ret, corners = cv2.findChessboardCorners(gray, PATTERN_SIZE)
    if ret:
        obj_points.append(objp)
        corners2 = cv2.cornerSubPix(gray,corners,(11,11),(-1,-1),
            (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001))
        img_points.append(corners2)
        print(f"ok: {f}")
    else:
        print(f"fail detect: {f}")

if len(obj_points) < 10:
    print("样本太少！")
    exit()

h,w = gray.shape
ret, K, D, rvecs, tvecs = cv2.calibrateCamera(obj_points, img_points, (w,h), None, None)
print(f"reprojection error: {ret:.4f}")
print("K:\n", K)
print("D:\n", D)

# 输出与 GUI 第①步相同格式的内参结果（config/intrinsics.json）
out = {
    "ok": True,
    "K": K.reshape(3, 3).tolist(),
    "D": D.ravel().tolist(),
    "width": w,
    "height": h,
    "rms": float(ret),
    "algorithm": "opencv-calibrateCamera (zhang)",
    "source": img_dir,
}
with open(CFG.INTRINSICS_JSON, "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2, ensure_ascii=False)
print("saved:", CFG.INTRINSICS_JSON)
