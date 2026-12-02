"""方法 A：四圆孔 + ArUco 靶标检测器。

包装现有 auto_config.auto_detect_scene（相机 ArUco→圆心 + 雷达圆孔 RANSAC +
圆心对应），不改检测逻辑，只把结果映射为统一 Detection。

scene 约定：
  dict(bag=..., roi=<6元组或None>, intrinsics_override=<dict或None>, verbose=bool)
"""
import numpy as np

from .base import Detector, Detection


class CircleArucoDetector(Detector):
    feature_type = "circle_center"

    def detect(self, scene, target, cfg=None):
        from auto_config import auto_detect_scene

        bag = scene.get("bag")
        if not bag:
            return Detection(ok=False, feature_type=self.feature_type,
                             reason="scene 缺少 bag")
        cam, lid, meta = auto_detect_scene(
            bag,
            verbose=bool(scene.get("verbose", False)),
            intrinsics_override=scene.get("intrinsics_override"),
            roi_override=scene.get("roi"),
        )
        if not meta.get("ok"):
            return Detection(ok=False, feature_type=self.feature_type,
                             diagnostics=meta,
                             reason=str(meta.get("reason", "检测失败")))

        # 置信度：圆心对应 RMSE 越小越好，1mm→0.9，5mm→0.5，10mm→0.1
        match_rmse = float(meta.get("match_rmse", 0.0))
        conf = float(np.clip(1.0 - match_rmse / 0.010, 0.0, 1.0))

        return Detection(
            ok=True, feature_type=self.feature_type,
            features=dict(camera_centers=meta["camera_centers"],
                          lidar_centers=meta["lidar_centers"],
                          camera_px=meta.get("camera_px")),
            confidence=conf,
            diagnostics={k: meta[k] for k in (
                "K", "D", "K_source", "roi", "roi_source", "plane_norm",
                "plane_center", "n_lidar_inliers", "match_rmse") if k in meta},
        )
