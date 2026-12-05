# -*- coding: utf-8 -*-
"""通用路径浏览 API 与页面接入测试。"""
import os

from calib_gui import app
from gui.fs_picker import browse


def test_browse_empty_returns_drives():
    r = browse("")
    assert r["ok"] is True
    assert len(r["drives"]) >= 1
    assert r["dirs"] == []


def test_browse_real_directory(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "file.txt").write_text("x", encoding="utf-8")
    r = browse(str(tmp_path))
    assert r["ok"] is True
    assert any(d["name"] == "sub" for d in r["dirs"])
    assert r["files"] == []  # 默认只列目录


def test_browse_with_files_and_ext_filter(tmp_path):
    (tmp_path / "a.py").write_text("x", encoding="utf-8")
    (tmp_path / "b.txt").write_text("x", encoding="utf-8")
    r = browse(str(tmp_path), include_files=True, file_exts={".py"})
    assert [f["name"] for f in r["files"]] == ["a.py"]


def test_browse_bad_path():
    r = browse("Z:/definitely_not_exists_xyz")
    assert r["ok"] is False
    assert "error" in r


def test_api_route():
    c = app.test_client()
    r = c.post("/api/fs/browse", json={}).get_json()
    assert r["ok"] is True and r["drives"]
    r = c.post("/api/fs/browse", json={"path": "/no/such/path"}).get_json()
    assert r["ok"] is False


def test_page_has_picker_on_all_path_inputs():
    html = app.test_client().get("/").get_data(as_text=True)
    for k in ("fsMask", "fsList", "openFsPicker", "fsConfirm"):
        assert k in html
    # 普通路径输入：选完只回填输入框
    for inp in ("acqFolder", "intriFolder"):
        assert "openFsPicker('" + inp + "','dir')" in html
    # bag 根目录是三处共用的运行时状态：选完必须自动应用并刷新列表
    for inp, cb in (("bagRootInput", "()=>applyBagRoot('bagRootInput')"),
                    ("bagRootInput2", "()=>applyBagRoot('bagRootInput2')"),
                    ("heBagRootInput", "heApplyBagRoot")):
        assert "openFsPicker('" + inp + "','dir'," + cb + ")" in html
    assert "if(FS_ONPICK) FS_ONPICK(FS_CUR);" in html


def test_apply_bag_root_binds_its_own_input():
    """回归：阶段②「数据准备」点应用必须提交 bagRootInput2 的值，
    不能固定读阶段①的 bagRootInput（否则换路径无效）。"""
    html = app.test_client().get("/").get_data(as_text=True)
    assert "applyBagRoot('bagRootInput')" in html
    assert "applyBagRoot('bagRootInput2')" in html
    assert "applyBagRoot()" not in html
    # 函数按 srcId 读取实际点击的输入框
    assert "const el=srcId?$(srcId):null" in html
    # 应用后同步手眼页共用的根目录显示
    assert "if($('heBagRootInput')) $('heBagRootInput').value=BAG_ROOT;" in html


def test_bag_root_picker_auto_applies_and_refreshes_both_lists():
    """回归：文件夹选择器选完 bag 根目录即生效，不能只回填输入框。

    阶段①「标定图像来源」和阶段②「选择 Bag 场景」都依赖 CFG.BAG_ROOT；
    若picker 只写输入框而不调用 apply，用户会以为路径没同步。
    """
    html = app.test_client().get("/").get_data(as_text=True)
    # applyBagRoot 同时刷新阶段② bag 列表与阶段①图像来源
    assert "await Promise.all([reloadBags(), loadIntrinsicSources()]);" in html
    # 手眼页改根目录时也要同步相机-雷达两阶段列表
    assert ("await Promise.all([reloadBags(), loadIntrinsicSources()]);"
            "  // 相机-雷达两阶段列表也同步刷新") in html
    # 三处共用根目录的 picker 都带 onPick 回调
    assert html.count("openFsPicker('bagRootInput','dir',") == 1
    assert html.count("openFsPicker('bagRootInput2','dir',") == 1
    assert html.count("openFsPicker('heBagRootInput','dir',") == 1


def test_switch_bag_root_refreshes_bag_list(tmp_path):
    """端到端：POST 新根目录后，阶段② bag 列表与阶段①图像来源都立即刷新。"""
    import config as CFG
    c = app.test_client()
    old = CFG.BAG_ROOT
    # 保存 settings.json 原文：CI 干净环境可能没有 data/ 目录，
    # 恢复时不能调用 set_bag_root（它会校验目录存在），直接还原文件即可。
    settings_path = CFG.SETTINGS_JSON
    old_settings = None
    if os.path.isfile(settings_path):
        with open(settings_path, encoding="utf-8") as f:
            old_settings = f.read()
    try:
        (tmp_path / "bagX").mkdir()
        (tmp_path / "bagX" / "meta.db3").write_bytes(b"")
        r = c.post("/api/bag_root", json={"bag_root": str(tmp_path)}).get_json()
        assert r["ok"] is True
        bags = c.get("/api/bags").get_json()["bags"]
        assert "bagX" in [b["name"] for b in bags]
        # 阶段①「标定图像来源」必须看到同一批 bag（不能仍用旧根目录）
        sources = c.get("/api/calib_sources").get_json()
        assert sources["bag_root"] == str(tmp_path)
        assert "bagX" in sources["bags"]
        # 切换到空目录后两处列表都清空
        empty = tmp_path / "empty"
        empty.mkdir()
        c.post("/api/bag_root", json={"bag_root": str(empty)})
        assert c.get("/api/bags").get_json()["bags"] == []
        assert c.get("/api/calib_sources").get_json()["bags"] == []
    finally:
        CFG.BAG_ROOT = old
        if old_settings is None:
            if os.path.isfile(settings_path):
                os.remove(settings_path)
        else:
            with open(settings_path, "w", encoding="utf-8") as f:
                f.write(old_settings)
