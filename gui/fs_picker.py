# -*- coding: utf-8 -*-
"""通用本地目录/文件浏览 API，供前端路径选择弹窗使用。

只读浏览：列出给定目录下的子目录（可选列出文件），并返回磁盘根目录与上级目录，
便于从任意盘符逐级导航。输入路径不存在或无权限时返回明确错误，不抛异常。
"""
import os
import string

from flask import Blueprint, jsonify, request

bp = Blueprint("fs_picker", __name__)


def _drives():
    """Windows 下返回可用盘符（如 C:\\、D:\\）；其它平台返回 ["/"]。"""
    if os.name == "nt":
        out = []
        for letter in string.ascii_uppercase:
            root = f"{letter}:\\"
            if os.path.isdir(root):
                out.append(root)
        return out
    return ["/"]


def browse(path, include_files=False, file_exts=None):
    """浏览目录，返回结果字典。

    path: 要浏览的目录路径；空串时返回磁盘根目录列表。
    include_files: 是否列出文件（默认只列目录）。
    file_exts: 文件扩展名白名单（小写，含点），None 表示不过滤。
    """
    path = (path or "").strip()
    result = {"ok": True, "path": path, "parent": "", "drives": _drives(),
              "dirs": [], "files": []}

    if not path:
        return result
    if not os.path.isdir(path):
        return {"ok": False, "error": f"目录不存在或不可访问：{path}",
                "path": path, "parent": "", "drives": _drives(),
                "dirs": [], "files": []}

    path = os.path.abspath(path)
    parent = os.path.dirname(path)
    result["path"] = path
    result["parent"] = parent if parent != path else ""

    try:
        names = sorted(os.listdir(path))
    except OSError as e:
        return {"ok": False, "error": f"无法读取目录：{e}",
                "path": path, "parent": result["parent"],
                "drives": _drives(), "dirs": [], "files": []}

    for name in names:
        full = os.path.join(path, name)
        if os.path.isdir(full):
            result["dirs"].append({"name": name, "path": full})
        elif include_files and os.path.isfile(full):
            if file_exts:
                ext = os.path.splitext(name)[1].lower()
                if ext not in file_exts:
                    continue
            result["files"].append({"name": name, "path": full})
    return result


@bp.route("/api/fs/browse", methods=["POST"])
def api_fs_browse():
    data = request.get_json(force=True) or {}
    mode = data.get("mode", "dir")  # dir | file
    include_files = mode == "file"
    file_exts = None
    if include_files and data.get("exts"):
        exts = data["exts"]
        if isinstance(exts, str):
            exts = [exts]
        file_exts = {e.lower() if str(e).startswith(".") else "." + str(e).lower()
                     for e in exts}
    return jsonify(browse(data.get("path", ""), include_files, file_exts))
