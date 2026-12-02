"""外参标定统一流程（GUI 与 CLI 共用）。

统一三件事，避免「GUI 能跑、脚本结果不同」：

1. **场景解析**：不再依赖 `config.py` 里会过期的硬编码 `BAGS`。优先用
   settings.json 中人工确认过的 ROI 库（对应 GUI 第②步确认过的场景），
   其次扫描抽取产物，最后才回退到 `CFG.BAGS`。
2. **配置应用**：GUI 编辑的 K/D、几何、话题、ROI 写入 CFG；所有下游模块
   已改为运行时读取 `CFG.*`，无需逐模块反射同步。
3. **标定 + 保存 + 叠加图**：GUI worker 与命令行入口都调用这里的同一实现。
"""
import glob
import json
import os

import config as CFG
from auto_config import auto_calibrate


def resolve_bags(bags=None):
    """解析要标定的场景列表。

    优先级：显式传入 > settings.json 的 bags > 人工 ROI 库 > 抽取产物扫描 > CFG.BAGS。
    人工 ROI 库优先级高于硬编码 BAGS：纯自动 ROI 在部分数据上会失败
    （rectangle err），而人工确认过的框是可靠输入。
    """
    if bags:
        return list(bags)
    s = CFG.load_settings()
    if s.get("bags"):
        return list(s["bags"])
    if CFG.ROI_DB:
        return list(CFG.ROI_DB.keys())
    names = set()
    for marker in ("_img_", "_cloud.npy", "_frames.npz"):
        for p in glob.glob(os.path.join(CFG.DATA_DIR, "*" + marker + "*")):
            names.add(os.path.basename(p).split(marker)[0])
    if names:
        return sorted(names)
    return list(CFG.BAGS)


def apply_config(cfg=None):
    """把 GUI 编辑的配置写入 CFG（进程内生效），下游函数立即读到新值。

    持久化由调用方显式完成（GUI 的 /api/config 或 worker），这里只改内存。
    """
    if not cfg:
        return
    for name in ("K_BAG", "D_BAG", "IMG_TOPIC", "PC_TOPIC"):
        val = cfg.get(name)
        if val is not None:
            setattr(CFG, name, val)
    if cfg.get("geometry"):
        CFG.apply_geometry(cfg["geometry"], persist=False)
    if cfg.get("ROI_DB"):
        CFG.ROI_DB = cfg["ROI_DB"]


def run_calibration(bags=None, cfg=None, log_cb=None, save=True, n_boot=300):
    """执行外参标定；返回 result dict。GUI worker 与 CLI 共用此入口。"""
    bags = resolve_bags(bags)
    log = log_cb or (lambda _m: None)
    apply_config(cfg)

    override = None
    if cfg and cfg.get("K_BAG"):
        override = dict(K=cfg["K_BAG"], D=cfg.get("D_BAG", [0, 0, 0, 0, 0]))
        log("使用 GUI 中填写的相机内参")

    # 人工确认过的 ROI 优先于自动 ROI（纯自动路径在部分数据上会 rectangle err）
    roi_db = (cfg or {}).get("ROI_DB") or CFG.ROI_DB
    used_roi = {b: roi_db[b] for b in bags if b in roi_db}
    if used_roi:
        log(f"使用人工确认的 ROI: {', '.join(b[-8:] for b in used_roi)}")

    result = auto_calibrate(bags, verbose=False,
                            intrinsics_override=override, roi_db=used_roi)
    for sc in result["scenes"]:
        log(f"  {sc['bag']}: 单场景 RMSE={sc['rmse_m']*1000:.2f} mm")

    if save:
        with open(CFG.CALIB_JSON, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        log(f"联合 RMSE={result['rmse_m']*1000:.2f} mm (N={result['n_pairs']})")
        log(f"已保存 {CFG.CALIB_JSON}")
        # 质量诊断单独存文件，不污染标定结果本身
        try:
            from calibration_quality import diagnose, summarize
            q = diagnose(result, n_boot=n_boot)
            with open(CFG.QUALITY_JSON, "w", encoding="utf-8") as f:
                json.dump(q, f, indent=2, ensure_ascii=False)
            log(summarize(q))
            log(f"质量诊断已保存 {CFG.QUALITY_JSON}")
        except Exception as e:
            log(f"质量诊断失败: {e}")
    return result


def detect_scenes(scenes, target=None, log_cb=None):
    """用统一检测器契约批量检测场景，返回 [(scene, Detection), ...]。

    scenes: [dict(...), ...]，每项按靶标类型的 scene 约定提供输入。
    target: 靶标 id 或定义 dict；默认取活动靶标。
    这是扩展入口：新增靶标只需注册 Detector，本函数与下游无需改动。
    """
    import detectors as DET

    log = log_cb or (lambda _m: None)
    t = target or CFG.active_target_id()
    out = []
    for sc in scenes:
        d = DET.detect_scene(sc, t)
        if d.ok:
            log(f"  {sc.get('bag', '?')}: 检测成功 "
                f"({d.feature_type}, 置信度 {d.confidence:.2f})")
        else:
            log(f"  {sc.get('bag', '?')}: 检测失败 - {d.reason}")
        out.append((sc, d))
    return out


def generate_overlays(result, log_cb=None):
    """为每场景生成重投影叠加图；返回实际生成数量。"""
    from validate import evaluate, draw_overlay

    log = log_cb or (lambda _m: None)
    n = 0
    for item in evaluate(result, verbose=False):
        cloud = f"{CFG.DATA_DIR}/{item['bag']}_cloud.npy"
        if not os.path.exists(cloud):
            continue
        out = os.path.join(CFG.OUT_DIR, f"overlay_{item['bag']}.png")
        draw_overlay(item, result["T_cam_lidar"], result["K"],
                     result.get("D", [0, 0, 0, 0, 0]), cloud, out)
        n += 1
    log(f"重投影叠加图已生成 ({n} 场景)")
    return n
