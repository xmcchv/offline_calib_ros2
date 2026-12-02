"""方法 C：高反圆环靶标检测器（完整链路，实验性）。

相机侧与方法 A 完全相同（ArUco → solvePnP → 圆心），雷达侧改用
ring_detect 的强度圆环检测，最后复用 match_centers 做圆心配对。

scene 约定（与方法 A 同源）：
  dict(bag=..., roi=<6元组或None>, intrinsics_override=<dict或None>,
       cloud=<ndarray或None>, verbose=bool)
  cloud 显式给出时直接用（合成数据/预览）；否则从 <bag>_cloud.npy 加载。
"""
import glob
import os

import numpy as np

from .base import Detector, Detection


class HighReflectRingDetector(Detector):
    feature_type = "circle_center"

    def detect(self, scene, target, cfg=None):
        import config as CFG
        from camera_detect import detect as cam_detect
        from auto_config import match_centers
        from calibrate import sort_pattern_centers
        from validate import project_cam
        from .ring_detect import detect_ring_centers

        bag = scene.get("bag", "")
        verbose = bool(scene.get("verbose", False))
        det_cfg = (target or {}).get("detection") or {}

        # ---- 相机侧：复用方法 A ----
        override = scene.get("intrinsics_override")
        if override and override.get("K"):
            K = np.asarray(override["K"], float).tolist()
            D = np.asarray(override.get("D", [0, 0, 0, 0, 0]), float).tolist()
        else:
            K, D = CFG.K_BAG, CFG.D_BAG
        imgs = sorted(x for x in glob.glob(f"{CFG.DATA_DIR}/{bag}_img_*.png")
                      if "_aruco" not in x) if bag else []
        if not imgs:
            return Detection(ok=False, feature_type=self.feature_type,
                             reason="无相机图像（scene 需 bag 且有抽取图像）")
        cr = cam_detect(imgs[0], K=K, D=D, verbose=verbose)
        if not cr["ok"]:
            return Detection(ok=False, feature_type=self.feature_type,
                             reason="camera: " + str(cr.get("reason")))
        cam = sort_pattern_centers(cr["centers_cam"], "camera")

        # ---- 雷达侧：强度圆环检测 ----
        cloud = scene.get("cloud")
        if cloud is None:
            path = f"{CFG.DATA_DIR}/{bag}_cloud.npy"
            if not os.path.exists(path):
                return Detection(ok=False, feature_type=self.feature_type,
                                 reason="无点云（scene 需 bag 且有抽取点云）")
            cloud = np.load(path)
        rr = detect_ring_centers(
            cloud, roi=scene.get("roi"),
            dw=(target or {}).get("geometry", {}).get("DELTA_WIDTH_CIRC"),
            dh=(target or {}).get("geometry", {}).get("DELTA_HEIGHT_CIRC"),
            radius=(target or {}).get("geometry", {}).get("CIRCLE_RADIUS"),
            det_cfg=det_cfg, verbose=verbose)
        if not rr["ok"]:
            return Detection(ok=False, feature_type=self.feature_type,
                             diagnostics=dict(threshold_info=rr.get("threshold_info"),
                                              candidates=rr.get("candidates")),
                             reason="lidar: " + str(rr.get("reason")))

        lid = sort_pattern_centers(rr["centers"], "lidar")
        lid, match_rmse = match_centers(lid, cam)
        u, v = project_cam(cam, K, D)

        return Detection(
            ok=True, feature_type=self.feature_type,
            features=dict(camera_centers=cam.tolist(), lidar_centers=lid.tolist(),
                          camera_px=np.column_stack([u, v]).tolist()),
            confidence=float(np.clip(1.0 - match_rmse / 0.010, 0.0, 1.0)),
            diagnostics=dict(K=K, D=D, K_source="CFG",
                             match_rmse=float(match_rmse),
                             threshold_info=rr.get("threshold_info"),
                             n_candidates=len(rr.get("candidates", [])),
                             rect_err=rr.get("rect_err"),
                             experimental=True),
        )
