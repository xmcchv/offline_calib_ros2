# -*- coding: utf-8 -*-
"""路径作用域隔离测试：内参 / 外参 A/B/C / 手眼各自独立的路径状态。"""
import config as CFG
from calib_gui import app


def test_all_scopes_defined_with_distinct_data_dirs():
    assert set(CFG.SCOPES) == {"intrinsic", "a", "b", "c", "hand_eye"}
    dirs = [CFG.DATA_DIRS[s] for s in CFG.SCOPES]
    assert len(set(dirs)) == len(dirs), "各作用域抽取目录必须互不相同"


def test_active_scope_switches_mirrors():
    """切换作用域时 BAG_ROOT/DATA_DIR 镜像跟随，未知 scope 不改动。"""
    old = CFG.ACTIVE_SCOPE
    try:
        for s in CFG.SCOPES:
            assert CFG.set_active_scope(s) is True
            assert CFG.BAG_ROOT == CFG.BAG_ROOTS[s]
            assert CFG.DATA_DIR == CFG.DATA_DIRS[s]
        assert CFG.set_active_scope("not_a_scope") is False
        assert CFG.ACTIVE_SCOPE == CFG.SCOPES[-1]
    finally:
        CFG.set_active_scope(old)


def test_request_scope_activates_matching_mirror():
    """before_request 按 scope 切换当前路径，方法专属接口强制自己的 scope。"""
    c = app.test_client()
    old = CFG.ACTIVE_SCOPE
    try:
        c.get("/api/bags?scope=c")
        assert CFG.ACTIVE_SCOPE == "c"
        assert CFG.DATA_DIR == CFG.DATA_DIRS["c"]
        # cb_ext / ring_ext / hand_eye 接口强制 scope，不依赖调用方传参
        c.get("/api/cb_ext/status")
        assert CFG.ACTIVE_SCOPE == "b"
        c.get("/api/ring_ext/config")
        assert CFG.ACTIVE_SCOPE == "c"
        c.get("/api/quality")
        assert CFG.ACTIVE_SCOPE == "a"
    finally:
        CFG.set_active_scope(old)
