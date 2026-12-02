"""统一场景数据模型。

方法 A（圆孔点对点）与方法 B（棋盘格平面配准）的检测结果形态不同，
但都需要：来源标注、检出特征、单场景外参、诊断信息。Scene 把它们统一，
供质量诊断、三维视图、叠加图消费。

设计要点：
  - Scene 是内存中的统一结构；to_result_dict() 输出与现有 calibration.json
    的 scenes 元素完全一致的字典，保证所有下游（读 JSON 的）零改动。
  - from_result_dict() 可从现有 calibration.json 还原，兼容历史数据。
  - Detection（detectors 包）作为 features 的来源，但 Scene 不依赖具体检测器。
"""
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Scene:
    bag: str
    feature_type: str = ""
    features: dict = field(default_factory=dict)
    T: np.ndarray = None              # (4,4) 单场景外参，可选
    rmse_m: float = None
    confidence: float = 1.0
    diagnostics: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)

    def to_result_dict(self):
        """输出与 calibration.json scenes 元素兼容的 dict。

        圆孔场景包含 camera/lidar/camera_px/roi；棋盘格场景包含 board
        平面信息（当前 calibration.json 尚无此类场景，字段留扩展）。
        """
        d = dict(bag=self.bag, auto=True)
        if self.T is not None:
            d["T"] = np.asarray(self.T, float).tolist()
        if self.rmse_m is not None:
            d["rmse_m"] = float(self.rmse_m)
        f = self.features
        if "camera_centers" in f:
            d["camera"] = np.asarray(f["camera_centers"], float).tolist()
            d["lidar"] = np.asarray(f["lidar_centers"], float).tolist()
            if f.get("camera_px") is not None:
                d["camera_px"] = np.asarray(f["camera_px"], float).tolist()
            for k in ("roi", "roi_source"):
                if k in self.diagnostics:
                    d[k] = self.diagnostics[k]
        if "n_cam" in f and "p_cam" in f:
            d["board"] = dict(n_cam=np.asarray(f["n_cam"], float).tolist(),
                              p_cam=np.asarray(f["p_cam"], float).tolist(),
                              n_lidar=np.asarray(f.get("n_lidar", [0, 0, 0]), float).tolist())
        return d

    @classmethod
    def from_result_dict(cls, d):
        """从现有 calibration.json 的 scene dict 还原 Scene。"""
        features = {}
        if "camera" in d and "lidar" in d:
            features.update(camera_centers=d["camera"], lidar_centers=d["lidar"],
                            camera_px=d.get("camera_px"))
        if "board" in d:
            features.update(d["board"])
        diag = {k: d[k] for k in ("roi", "roi_source") if k in d}
        return cls(bag=d.get("bag", ""),
                   feature_type="circle_center" if "camera" in d else "board_plane",
                   features=features,
                   T=np.asarray(d["T"], float) if d.get("T") is not None else None,
                   rmse_m=d.get("rmse_m"), diagnostics=diag,
                   meta={k: d[k] for k in ("auto",) if k in d})

    def to_quality_input(self):
        """供质量诊断 _view_coverage / quality_poses 的输入：需要 camera 圆心。"""
        if "camera_centers" not in self.features:
            return None
        return dict(bag=self.bag, camera=np.asarray(self.features["camera_centers"], float),
                    lidar=np.asarray(self.features.get("lidar_centers", []), float),
                    rmse_m=self.rmse_m)

    @classmethod
    def from_detection(cls, scene_input, detection, T=None, rmse_m=None):
        """从检测器输出 + scene 输入构造 Scene（pipeline 新入口用）。"""
        return cls(bag=scene_input.get("bag", ""),
                   feature_type=detection.feature_type,
                   features=detection.features, T=T, rmse_m=rmse_m,
                   confidence=detection.confidence,
                   diagnostics=detection.diagnostics,
                   meta={k: scene_input[k] for k in ("source", "target_id") if k in scene_input})
