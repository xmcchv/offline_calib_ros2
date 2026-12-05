#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ROS2 离线相机-雷达标定 GUI 入口（Flask，无需 tkinter/matplotlib）。

启动：
    python calib_gui.py
然后浏览器打开 http://127.0.0.1:5089 。

一条流水线覆盖：棋盘格相机内参标定 → bag 抽取与雷达 ROI 人工确认 →
相机-雷达外参标定 → RGB 映射点云 / 3D 可视化检验。

代码按职责放在 gui/ 包内：
  basic.py        基础配置、bag 列表 API
  intrinsic.py    内参标定 API
  extrinsic.py    抽取 / ROI / 外参标定 / 结果 API
  scene_builder.py 点云取色、z-buffer、后染色剔除与辅助几何
  scene.py        3D 可视化页面与 /api/scene
  state.py        共享常量、任务状态与配置同步
前端单页在 gui/index.html；3D 页面与静态资源在 web_3d/。
"""
import os
import threading
import webbrowser

from flask import Flask, request

import config as CFG
from gui import (acquire, basic, chessboard_ext, extrinsic, fs_picker,
                 hand_eye_ext, intrinsic, ring_ext, scene, viz_report)

app = Flask(__name__)
PORT = 5089


@app.before_request
def _activate_scope():
    """按请求里的 scope 切换当前路径作用域（bag 根目录 + 抽取数据目录）。

    前端每个功能区块都带自己的 scope：intrinsic / a / b / c / hand_eye。
    缺省 'a' 保持 CLI 与旧调用的行为。下游模块统一读 CFG.BAG_ROOT/CFG.DATA_DIR 镜像。
    """
    # 方法专属 API 固定其 scope，避免调用方漏传导致读到方法 A 的数据目录。
    path = request.path
    if path.startswith("/api/cb_ext/"):
        scope = "b"
    elif path.startswith("/api/ring_ext/"):
        scope = "c"
    elif path.startswith("/api/hand_eye/"):
        scope = "hand_eye"
    else:
        scope = request.args.get("scope")
        if not scope and request.is_json:
            scope = (request.get_json(silent=True) or {}).get("scope")
    CFG.set_active_scope(scope or "a")

app.register_blueprint(acquire.bp)
app.register_blueprint(basic.bp)
app.register_blueprint(intrinsic.bp)
app.register_blueprint(extrinsic.bp)
app.register_blueprint(scene.bp)
app.register_blueprint(viz_report.bp)
app.register_blueprint(chessboard_ext.bp)
app.register_blueprint(ring_ext.bp)
app.register_blueprint(hand_eye_ext.bp)
app.register_blueprint(fs_picker.bp)

_HERE = os.path.dirname(os.path.abspath(__file__))


@app.route("/")
def index():
    # 每次请求读取，避免改完前端还要重启服务才能看到更新
    with open(os.path.join(_HERE, "gui", "index.html"), encoding="utf-8") as f:
        return f.read()


if __name__ == "__main__":
    print(f"标定 GUI 启动: http://127.0.0.1:{PORT}")
    print("按 Ctrl+C 退出")
    threading.Timer(1.0, lambda: webbrowser.open(f"http://127.0.0.1:{PORT}")).start()
    app.run(host="127.0.0.1", port=PORT, debug=False)
