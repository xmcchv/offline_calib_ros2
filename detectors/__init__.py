"""统一靶标检测契约。

每种靶标提供一个 Detector：detect(scene, target, cfg) → Detection。
上游（calibration_pipeline / GUI）只依赖此契约，不直接调用某方法的私有检测函数。

Detection 是纯数据：
  ok          是否成功
  feature_type 特征类型（circle_center / board_plane），决定下游用哪种求解器
  features    特征字典（点对：camera/lidar centers；平面：法向+原点+点集）
  confidence  检测置信度（0~1，由各方法定义）
  diagnostics 诊断信息（RMSE、点数、内参来源等），不参与求解
  reason      失败原因
"""
from .base import Detection, Detector, get_detector, detect_scene, register, registered_types

# 注册内置检测器；新靶标在各自模块内 register 或从此处扩展。
from . import circle_aruco, chessboard, high_reflect_ring  # noqa: E402,F401
register("circle_aruco", circle_aruco.CircleArucoDetector)
register("chessboard", chessboard.ChessboardDetector)
register("high_reflect_ring", high_reflect_ring.HighReflectRingDetector)

__all__ = ["Detection", "Detector", "get_detector", "detect_scene", "register",
           "registered_types"]
