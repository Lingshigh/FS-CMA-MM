"""
开发启动脚本 - 运行: python run.py
自动将工作目录切换到本文件所在的 backend/ 目录
"""
import os
import sys

# ── 关键：强制将工作目录和模块搜索路径切换到 backend/ ──────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))   # run.py 所在目录
os.chdir(BASE_DIR)                                       # 切换工作目录
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)                         # 注册到模块搜索路径

import uvicorn

if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        reload_dirs=[
            os.path.join(BASE_DIR, "app"),
            os.path.join(BASE_DIR, "ml"),
        ],
        log_level="info",
    )

