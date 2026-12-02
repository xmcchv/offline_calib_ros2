"""方法 B：棋盘格平面约束检测器。

包装现有 chessboard_calib.detect_board_pose + chessboard_extrinsic.fit_plane，
不改检测逻辑。scene 为 GUI 第②步方法 B 点选后构造的场景：
  dict(bag=..., image=..., n_cam=[3], p_cam=[3], n_lidar=[3] or None,
       lidar_points=(M,3), err_px=..., plane_rms_m=...)
"""
import numpy as np

from .base import Detector, Detection


class ChessboardDetector(Detector):
    feature_type = "board_plane"

    def detect(self, scene, target, cfg=None):
        from chessboard_extrinsic import fit_plane, orient_normal_towards

        need = ("n_cam", "p_cam", "lidar_points")
        miss = [k for k in need if scene.get(k) is None]
        if miss:
            return Detection(ok=False, feature_type=self.feature_type,
                             reason=f"scene 缺少字段: {miss}")

        n_cam = np.asarray(scene["n_cam"], float).ravel()
        p_cam = np.asarray(scene["p_cam"], float).ravel()
        pts = np.asarray(scene["lidar_points"], float).reshape(-1, 3)
        if n_cam.shape != (3,) or p_cam.shape != (3,):
            return Detection(ok=False, feature_type=self.feature_type,
                             reason="n_cam / p_cam 必须是三维向量")

        n_lidar = scene.get("n_lidar")
        if n_lidar is None:
            try:
                c, n, rms, n_used = fit_plane(pts)
                n = orient_normal_towards(n, np.zeros(3))
                n_lidar = n
            except Exception as e:
                return Detection(ok=False, feature_type=self.feature_type,
                                 reason=f"雷达板面拟合失败: {e}")
        else:
            n_lidar = np.asarray(n_lidar, float).ravel()
            rms = float(scene.get("plane_rms_m", 0.0))
            n_used = len(pts)

        # 置信度：角点重投影误差 0.5px→0.9，3px→0.1；平面 RMS 作次要惩罚
        err_px = float(scene.get("err_px", 0.0))
        conf = float(np.clip(1.0 - err_px / 3.0, 0.0, 1.0))
        if rms > 0:
            conf *= float(np.clip(1.0 - rms / 0.05, 0.5, 1.0))

        return Detection(
            ok=True, feature_type=self.feature_type,
            features=dict(n_cam=n_cam.tolist(), p_cam=p_cam.tolist(),
                          n_lidar=np.asarray(n_lidar, float).ravel().tolist(),
                          lidar_points=pts.tolist()),
            confidence=conf,
            diagnostics=dict(bag=scene.get("bag"), image=scene.get("image"),
                             err_px=err_px, plane_rms_m=float(rms),
                             n_used=int(n_used)),
        )
