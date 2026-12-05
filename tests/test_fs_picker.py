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
    """回归：点应用按输入框所属作用域提交，不再全局同步。"""
    html = app.test_client().get("/").get_data(as_text=True)
    assert "applyBagRoot('bagRootInput')" in html
    assert "applyBagRoot('bagRootInput2')" in html
    assert "applyBagRoot()" not in html
    # 三处输入框映射到不同作用域
    assert "if(srcId==='bagRootInput') return 'intrinsic';" in html
    assert "if(srcId==='heBagRootInput') return 'hand_eye';" in html
    assert "return CURRENT_SCOPE;  // bagRootInput2" in html
    # 应用只刷新自己作用域，不再把值写给手眼输入框
    assert "if(scope==='intrinsic') await loadIntrinsicSources();" in html
    assert "if(scope==='hand_eye'){ if(typeof heLoadBags==='function') await heLoadBags(); }" in html
    assert "else await reloadBags(scope);" in html


def test_bag_root_picker_auto_applies_and_refreshes_own_scope():
    """回归：文件夹选择器选完即生效，且只作用于该作用域自己的列表。"""
    html = app.test_client().get("/").get_data(as_text=True)
    assert "await loadIntrinsicSources();" in html
    assert "await reloadBags(scope);" in html
    assert html.count("openFsPicker('bagRootInput','dir',") == 1
    assert html.count("openFsPicker('bagRootInput2','dir',") == 1
    assert html.count("openFsPicker('heBagRootInput','dir',") == 1
    # 切方法时切 scope 并重载该方法自己的 bag 列表
    assert "CURRENT_SCOPE=m;" in html
    assert "await reloadBags(m);" in html


def test_scope_paths_are_isolated(tmp_path):
    """端到端：五个作用域的 bag 根目录互不串扰，抽取目录也各自独立。"""
    import config as CFG
    c = app.test_client()
    old_roots = dict(CFG.BAG_ROOTS)
    old_scope = CFG.ACTIVE_SCOPE
    settings_path = CFG.SETTINGS_JSON
    old_settings = None
    if os.path.isfile(settings_path):
        with open(settings_path, encoding="utf-8") as f:
            old_settings = f.read()
    try:
        dirs = {}
        for s in CFG.SCOPES:
            d = tmp_path / s
            d.mkdir()
            dirs[s] = d
            # 每个作用域一个专属 bag
            bd = d / f"bag_{s}"
            bd.mkdir()
            (bd / "meta.db3").write_bytes(b"")

        for s in CFG.SCOPES:
            r = c.post("/api/bag_root", json={"bag_root": str(dirs[s]), "scope": s}).get_json()
            assert r["ok"] is True

        # 每个作用域只看到自己的 bag，且根目录回读正确
        for s in CFG.SCOPES:
            data = c.get(f"/api/bags?scope={s}").get_json()
            assert data["scope"] == s
            assert [b["name"] for b in data["bags"]] == [f"bag_{s}"]
            assert data["bag_root"] == str(dirs[s])

        # 内参来源也只读 intrinsic 根目录
        sources = c.get("/api/calib_sources?scope=intrinsic").get_json()
        assert sources["bag_root"] == str(dirs["intrinsic"])
        assert "bag_intrinsic" in sources["bags"]
        assert "bag_a" not in sources["bags"]

        # 抽取目录按作用域不同（A 沿用历史目录，B/C/内参/手眼各自独立）
        paths = c.get("/api/scope_paths").get_json()["scopes"]
        assert paths["a"]["data_dir"] != paths["b"]["data_dir"]
        assert paths["b"]["data_dir"] != paths["c"]["data_dir"]
        assert paths["hand_eye"]["data_dir"] != paths["a"]["data_dir"]
    finally:
        CFG.BAG_ROOTS.update(old_roots)
        CFG.set_active_scope(old_scope)
        if old_settings is None:
            if os.path.isfile(settings_path):
                os.remove(settings_path)
        else:
            with open(settings_path, "w", encoding="utf-8") as f:
                f.write(old_settings)
