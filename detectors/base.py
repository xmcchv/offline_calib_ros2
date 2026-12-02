"""检测器协议与注册表。

新靶标接入只需：实现 Detector.detect() → register() 注册，无需改 pipeline。
"""
from dataclasses import dataclass, field


@dataclass
class Detection:
    ok: bool
    feature_type: str = ""
    features: dict = field(default_factory=dict)
    confidence: float = 1.0
    diagnostics: dict = field(default_factory=dict)
    reason: str = ""

    def to_dict(self):
        return dict(ok=self.ok, feature_type=self.feature_type,
                    features=self.features, confidence=self.confidence,
                    diagnostics=self.diagnostics, reason=self.reason)


class Detector:
    """检测器基类；子类实现 detect(scene, target, cfg) → Detection。"""

    feature_type = ""

    def detect(self, scene, target, cfg=None):
        raise NotImplementedError


_REGISTRY = {}


def register(target_type, detector_cls):
    """按 target['type'] 注册检测器（重复注册覆盖，便于扩展）。"""
    _REGISTRY[target_type] = detector_cls()


def registered_types():
    """返回已注册的靶标类型列表。"""
    return sorted(_REGISTRY)


def get_detector(target_type):
    if target_type not in _REGISTRY:
        raise KeyError(f"未注册靶标类型 {target_type!r}；可用: {list(_REGISTRY)}")
    return _REGISTRY[target_type]


def detect_scene(scene, target, cfg=None):
    """按靶标类型分派检测器；target 可为 id 字符串或靶标定义 dict。"""
    if isinstance(target, str):
        import config as CFG
        target = CFG.load_target(target)
    det = get_detector(target.get("type", ""))
    d = det.detect(scene, target, cfg)
    if not d.feature_type:
        d.feature_type = target.get("feature_type", "")
    return d
