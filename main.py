# -*- coding: utf-8 -*-
"""程序入口：python main.py"""
import sys

# 注意导入顺序：torch / ultralytics 必须在 PyQt5 之前导入。
# 在 Windows 上先导入 PyQt5 再导入 torch，会报 WinError 1114（c10.dll 初始化失败）。
import torch  # noqa: F401

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QApplication

from ui.main_window import MainWindow
from utils.db import init_db


def main():
    # 高 DPI 屏幕适配（必须在创建 QApplication 之前调用）
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)

    init_db()
    app = QApplication(sys.argv)
    app.setApplicationName("输电线路缺陷检测系统")

    window = MainWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
