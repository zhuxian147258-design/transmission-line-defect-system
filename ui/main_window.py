# -*- coding: utf-8 -*-
"""主界面：输电线路缺陷检测系统。

结构：
    左侧  模型选择 + 参数 + 操作按钮
    中间  图像显示
    右侧  检测结果明细 / 历史记录
    底部  进度条 + 状态信息
"""
# 注意：Windows 下必须先导入 torch 再导入 PyQt5，否则会报
# OSError [WinError 1114] c10.dll 初始化失败（Qt 提前加载了冲突的 DLL）。
import torch  # noqa: F401  isort:skip

import datetime
import os

import cv2
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from core.detector import Detector, imread_unicode, imwrite_unicode, list_weights
from ui.worker import ImageWorker, VideoWorker
from utils.db import add_record, clear_records, fetch_records
from utils.excel_export import export_excel

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")
RESULT_HEADERS = ["图片", "类别", "置信度", "位置(x1,y1,x2,y2)", "耗时(ms)"]
HISTORY_HEADERS = ["时间", "模型", "图像数", "缺陷数", "平均耗时(ms)"]


def bgr_to_pixmap(img_bgr):
    """OpenCV BGR 图 -> QPixmap（copy 保证 numpy 内存不被回收）。"""
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888).copy()
    return QPixmap.fromImage(qimg)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.detector = None
        self.worker = None

        self.mode = "none"  # none / image / batch / video
        self.img_path = None
        self.batch_paths = []
        self.video_path = None

        self.vis_bgr = None
        self._raw_pixmap = None

        self.rows = []  # 导出 Excel 用
        self._errors = []
        self._total = 0
        self._img_count = 0
        self._defect_count = 0
        self._cost_sum = 0.0
        self._model_ready = False

        self._build_ui()
        self._populate_models()
        self.refresh_history()
        self._try_load_default_model()

    # ================== 界面搭建 ==================
    def _build_ui(self):
        self.setWindowTitle("输电线路缺陷检测系统（YOLOv8）")
        self.resize(1360, 820)
        self.setStyleSheet(
            """
            QGroupBox { font-weight: bold; border: 1px solid #cfd8dc;
                        border-radius: 6px; margin-top: 10px; padding-top: 8px; }
            QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; }
            QPushButton { padding: 7px 12px; }
            QPushButton:disabled { color: #9e9e9e; }
            """
        )

        central = QWidget()
        root = QHBoxLayout(central)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(10)

        root.addWidget(self._build_left_panel())
        root.addWidget(self._build_center(), 1)
        root.addWidget(self._build_right_panel())
        self.setCentralWidget(central)

        # 底部状态栏
        self.status_label = QLabel("就绪")
        self.info_label = QLabel("")
        self.progress = QProgressBar()
        self.progress.setFixedWidth(190)
        self.progress.setValue(0)

        sb = self.statusBar()
        sb.addWidget(self.status_label, 1)
        sb.addPermanentWidget(self.info_label)
        sb.addPermanentWidget(self.progress)

    def _build_left_panel(self):
        panel = QWidget()
        panel.setFixedWidth(270)
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(0, 0, 0, 0)

        # --- 模型与参数 ---
        box = QGroupBox("模型与参数")
        grid = QGridLayout(box)
        grid.addWidget(QLabel("模型权重"), 0, 0)
        self.model_combo = QComboBox()
        self.model_combo.currentIndexChanged.connect(self._on_model_changed)
        grid.addWidget(self.model_combo, 0, 1, 1, 2)

        grid.addWidget(QLabel("置信度"), 1, 0)
        self.conf_spin = QDoubleSpinBox()
        self.conf_spin.setRange(0.01, 0.99)
        self.conf_spin.setSingleStep(0.05)
        self.conf_spin.setValue(0.25)
        grid.addWidget(self.conf_spin, 1, 1, 1, 2)

        grid.addWidget(QLabel("IoU"), 2, 0)
        self.iou_spin = QDoubleSpinBox()
        self.iou_spin.setRange(0.05, 0.95)
        self.iou_spin.setSingleStep(0.05)
        self.iou_spin.setValue(0.45)
        grid.addWidget(self.iou_spin, 2, 1, 1, 2)

        self.lbl_device = QLabel("设备：-")
        self.lbl_device.setStyleSheet("color:#607d8b;")
        grid.addWidget(self.lbl_device, 3, 0, 1, 3)
        lay.addWidget(box)

        # --- 数据源 ---
        box2 = QGroupBox("数据源")
        v2 = QVBoxLayout(box2)
        self.btn_open_img = QPushButton("打开图片")
        self.btn_open_dir = QPushButton("打开文件夹（批量）")
        self.btn_open_video = QPushButton("打开视频")
        self.btn_open_img.clicked.connect(self.open_image)
        self.btn_open_dir.clicked.connect(self.open_folder)
        self.btn_open_video.clicked.connect(self.open_video)
        for b in (self.btn_open_img, self.btn_open_dir, self.btn_open_video):
            v2.addWidget(b)
        lay.addWidget(box2)

        # --- 操作 ---
        box3 = QGroupBox("检测操作")
        v3 = QVBoxLayout(box3)
        self.btn_detect = QPushButton("开始检测")
        self.btn_stop = QPushButton("停止")
        self.btn_save = QPushButton("保存结果图")
        self.btn_export = QPushButton("导出 Excel 报表")
        self.btn_clear = QPushButton("清空结果")
        self.btn_stop.setEnabled(False)
        self.btn_save.setEnabled(False)
        self.btn_export.setEnabled(False)

        self.btn_detect.clicked.connect(self.start_detect)
        self.btn_stop.clicked.connect(self.stop_detect)
        self.btn_save.clicked.connect(self.save_result)
        self.btn_export.clicked.connect(self.export_report)
        self.btn_clear.clicked.connect(self.clear_results)

        for b in (
            self.btn_detect,
            self.btn_stop,
            self.btn_save,
            self.btn_export,
            self.btn_clear,
        ):
            v3.addWidget(b)
        lay.addWidget(box3)
        lay.addStretch(1)
        return panel

    def _build_center(self):
        box = QGroupBox("图像显示")
        v = QVBoxLayout(box)
        self.img_label = QLabel("请打开图片、文件夹或视频")
        self.img_label.setAlignment(Qt.AlignCenter)
        self.img_label.setMinimumSize(400, 300)
        self.img_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.img_label.setStyleSheet(
            "background:#f5f5f5; border:1px solid #d0d0d0; color:#9e9e9e;"
        )
        v.addWidget(self.img_label)
        return box

    def _build_right_panel(self):
        panel = QWidget()
        panel.setFixedWidth(430)
        v = QVBoxLayout(panel)
        v.setContentsMargins(0, 0, 0, 0)

        self.tabs = QTabWidget()

        # 结果明细
        self.table = QTableWidget(0, len(RESULT_HEADERS))
        self.table.setHorizontalHeaderLabels(RESULT_HEADERS)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setAlternatingRowColors(True)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.Stretch)
        header.setSectionResizeMode(4, QHeaderView.ResizeToContents)
        self.tabs.addTab(self.table, "检测结果")

        # 历史记录
        history_widget = QWidget()
        hv = QVBoxLayout(history_widget)
        hv.setContentsMargins(4, 4, 4, 4)
        self.history_table = QTableWidget(0, len(HISTORY_HEADERS))
        self.history_table.setHorizontalHeaderLabels(HISTORY_HEADERS)
        self.history_table.verticalHeader().setVisible(False)
        self.history_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.history_table.setAlternatingRowColors(True)
        hh = self.history_table.horizontalHeader()
        for i in range(len(HISTORY_HEADERS)):
            hh.setSectionResizeMode(i, QHeaderView.Stretch)
        hv.addWidget(self.history_table)

        btns = QHBoxLayout()
        btn_refresh = QPushButton("刷新")
        btn_clear_hist = QPushButton("清空历史")
        btn_refresh.clicked.connect(self.refresh_history)
        btn_clear_hist.clicked.connect(self.clear_history)
        btns.addWidget(btn_refresh)
        btns.addWidget(btn_clear_hist)
        hv.addLayout(btns)
        self.tabs.addTab(history_widget, "历史记录")

        v.addWidget(self.tabs)
        return panel

    # ================== 模型 ==================
    def _populate_models(self):
        self._model_ready = False
        self.model_combo.clear()
        weights = list_weights()
        if weights:
            for w in weights:
                self.model_combo.addItem(os.path.basename(w), w)
        else:
            self.model_combo.addItem("yolov8n.pt（首次使用会自动下载）", "yolov8n.pt")
        self._model_ready = True

    def _on_model_changed(self, _index):
        if not self._model_ready:
            return
        weight = self.model_combo.currentData()
        if not weight:
            return
        self._load_model(weight, silent=False)

    def _try_load_default_model(self):
        weight = self.model_combo.currentData()
        if weight and os.path.exists(weight):
            self._load_model(weight, silent=True)

    def _load_model(self, weight, silent=False):
        self.status_label.setText("正在加载模型 {} ...".format(os.path.basename(weight)))
        try:
            self.detector = Detector(weight)
            self.lbl_device.setText("设备：{}".format(self.detector.device))
            self.status_label.setText(
                "模型已加载：{}".format(os.path.basename(weight))
            )
        except Exception as exc:
            self.detector = None
            self.lbl_device.setText("设备：-")
            self.status_label.setText("模型加载失败")
            if not silent:
                QMessageBox.critical(self, "模型加载失败", str(exc))

    def _ensure_detector(self):
        if self.detector is not None:
            return self.detector
        weight = self.model_combo.currentData()
        if not weight:
            return None
        self._load_model(weight, silent=True)
        if self.detector is None:
            QMessageBox.critical(
                self,
                "无法加载模型",
                "请确认 models 目录下存在 .pt 权重文件，且已安装 ultralytics。",
            )
        return self.detector

    # ================== 数据源 ==================
    def open_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择图片", "", "图片 (*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff)"
        )
        if not path:
            return
        img = imread_unicode(path)
        if img is None:
            QMessageBox.warning(self, "读取失败", "无法读取该图片：{}".format(path))
            return
        self.mode = "image"
        self.img_path = path
        self._raw_pixmap = bgr_to_pixmap(img)
        self.vis_bgr = img
        self._rescale_display()
        self.btn_save.setEnabled(True)
        self.status_label.setText("已选择图片：{}".format(os.path.basename(path)))

    def open_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "选择图片文件夹")
        if not folder:
            return
        paths = []
        for root, _dirs, files in os.walk(folder):
            for name in files:
                if name.lower().endswith(IMG_EXTS):
                    paths.append(os.path.join(root, name))
        paths.sort()
        if not paths:
            QMessageBox.information(self, "提示", "该文件夹下没有找到图片文件。")
            return
        self.mode = "batch"
        self.batch_paths = paths
        first = imread_unicode(paths[0])
        if first is not None:
            self._raw_pixmap = bgr_to_pixmap(first)
            self.vis_bgr = first
            self._rescale_display()
            self.btn_save.setEnabled(True)
        self.status_label.setText(
            "已选择文件夹：共 {} 张图片，点击「开始检测」批量处理".format(len(paths))
        )

    def open_video(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择视频", "", "视频 (*.mp4 *.avi *.mov *.mkv *.flv)"
        )
        if not path:
            return
        self.mode = "video"
        self.video_path = path
        self.status_label.setText("已选择视频：{}".format(os.path.basename(path)))

    # ================== 检测流程 ==================
    def start_detect(self):
        if self.worker is not None and self.worker.isRunning():
            return
        if self.mode == "none" and not self.img_path:
            QMessageBox.information(
                self, "提示", "请先打开图片、文件夹或视频。"
            )
            return
        detector = self._ensure_detector()
        if detector is None:
            return

        self._reset_results()
        conf = self.conf_spin.value()
        iou = self.iou_spin.value()

        if self.mode == "video":
            if not self.video_path:
                return
            self.worker = VideoWorker(detector, self.video_path, conf, iou)
            self.worker.frame_ready.connect(self.on_video_frame)
            self.worker.failed.connect(self.on_failed)
            self.worker.finished_all.connect(self.on_video_finished)
            self.progress.setRange(0, 0)  # 视频用忙碌状态
        else:
            if self.mode == "batch":
                paths = self.batch_paths
            else:
                paths = [self.img_path]
            self.worker = ImageWorker(detector, paths, conf, iou)
            self.worker.progress.connect(self.on_progress)
            self.worker.one_done.connect(self.on_one_done)
            self.worker.failed.connect(self.on_failed)
            self.worker.finished_all.connect(self.on_finished)
            self.progress.setRange(0, max(1, len(paths)))
            self.progress.setValue(0)

        self._set_busy(True)
        self.worker.start()

    def _reset_results(self):
        self.table.setRowCount(0)
        self.rows = []
        self._errors = []
        self._img_count = 0
        self._defect_count = 0
        self._cost_sum = 0.0
        self.info_label.setText("")

    def _set_busy(self, busy):
        self.btn_detect.setEnabled(not busy)
        self.btn_open_img.setEnabled(not busy)
        self.btn_open_dir.setEnabled(not busy)
        self.btn_open_video.setEnabled(not busy)
        self.model_combo.setEnabled(not busy)
        self.btn_stop.setEnabled(busy)
        if busy:
            self.status_label.setText("检测中...")

    def on_progress(self, current, total):
        self.progress.setMaximum(max(1, total))
        self.progress.setValue(current)

    def on_one_done(self, path, img_bgr, boxes, cost_ms):
        self._img_count += 1
        self._defect_count += len(boxes)
        self._cost_sum += cost_ms

        vis = Detector.draw(img_bgr, boxes)
        self._raw_pixmap = bgr_to_pixmap(vis)
        self.vis_bgr = vis
        self._rescale_display()
        self.btn_save.setEnabled(True)

        name = os.path.basename(path)
        stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        if not boxes:
            self._append_result_row(name, "无缺陷", "", "", cost_ms)
            self.rows.append(
                {
                    "图片": name,
                    "类别": "无缺陷",
                    "置信度": None,
                    "x1": None,
                    "y1": None,
                    "x2": None,
                    "y2": None,
                    "耗时(ms)": round(cost_ms, 1),
                    "检测时间": stamp,
                }
            )
        else:
            for b in boxes:
                x1, y1, x2, y2 = b["xyxy"]
                self._append_result_row(
                    name, b["name"], "{:.3f}".format(b["conf"]), "({},{},{},{})".format(x1, y1, x2, y2), cost_ms
                )
                self.rows.append(
                    {
                        "图片": name,
                        "类别": b["name"],
                        "置信度": round(b["conf"], 4),
                        "x1": x1,
                        "y1": y1,
                        "x2": x2,
                        "y2": y2,
                        "耗时(ms)": round(cost_ms, 1),
                        "检测时间": stamp,
                    }
                )

        avg = self._cost_sum / self._img_count
        self.info_label.setText(
            "图像 {} | 缺陷 {} | 平均 {:.0f} ms".format(
                self._img_count, self._defect_count, avg
            )
        )

    def _append_result_row(self, img_name, cls_name, conf, pos, cost_ms):
        row = self.table.rowCount()
        self.table.insertRow(row)
        values = [
            img_name,
            cls_name,
            conf,
            pos,
            "{:.0f}".format(cost_ms),
        ]
        for col, val in enumerate(values):
            item = QTableWidgetItem(str(val))
            self.table.setItem(row, col, item)
        if self.table.rowCount() % 20 == 0:
            self.table.scrollToBottom()

    def on_finished(self, summary):
        self._set_busy(False)
        self.progress.setRange(0, 1)
        self.progress.setValue(1)

        avg = self._cost_sum / self._img_count if self._img_count else 0.0
        self.status_label.setText(
            "检测完成：{} 张图像，{} 处缺陷".format(self._img_count, self._defect_count)
        )
        self.btn_export.setEnabled(bool(self.rows))

        if self._img_count > 0 and self.detector is not None:
            detail = [
                {"path": os.path.basename(s["path"]), "count": len(s["boxes"])}
                for s in summary
            ][:200]
            add_record(
                os.path.basename(self.detector.weight),
                self.conf_spin.value(),
                self.iou_spin.value(),
                self._img_count,
                self._defect_count,
                round(avg, 2),
                detail,
            )
            self.refresh_history()

        if self._errors:
            QMessageBox.warning(
                self,
                "部分文件处理失败",
                "\n".join(self._errors[:10]),
            )

    def on_failed(self, message):
        self._errors.append(message)
        self.status_label.setText(message)

    # ================== 视频 ==================
    def on_video_frame(self, frame, boxes, fps, index):
        vis = Detector.draw(frame, boxes)
        self._raw_pixmap = bgr_to_pixmap(vis)
        self.vis_bgr = vis
        self._rescale_display()
        self.btn_save.setEnabled(True)
        self.info_label.setText(
            "帧 {:,} | {:.1f} FPS | 当前帧目标 {} 个".format(index, fps, len(boxes))
        )
        self.status_label.setText("视频检测中...")

    def on_video_finished(self):
        self._set_busy(False)
        self.progress.setRange(0, 1)
        self.progress.setValue(1)
        self.status_label.setText("视频检测结束")

    # ================== 停止 / 保存 / 导出 ==================
    def stop_detect(self):
        if self.worker is not None and self.worker.isRunning():
            self.worker.stop()
            self.status_label.setText("正在停止...")

    def save_result(self):
        if self.vis_bgr is None:
            return
        default = "result_{}.jpg".format(
            datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        )
        path, _ = QFileDialog.getSaveFileName(
            self, "保存结果图", default, "图片 (*.jpg *.png)"
        )
        if not path:
            return
        if imwrite_unicode(path, self.vis_bgr):
            self.status_label.setText("结果图已保存：{}".format(path))
        else:
            QMessageBox.warning(self, "保存失败", "无法写入文件：{}".format(path))

    def export_report(self):
        if not self.rows:
            QMessageBox.information(self, "提示", "当前没有可导出的检测结果。")
            return
        default = "检测报表_{}.xlsx".format(
            datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        )
        path, _ = QFileDialog.getSaveFileName(
            self, "导出 Excel", default, "Excel (*.xlsx)"
        )
        if not path:
            return
        try:
            export_excel(self.rows, path)
            QMessageBox.information(self, "导出成功", "报表已保存到：\n{}".format(path))
        except Exception as exc:
            QMessageBox.critical(self, "导出失败", str(exc))

    def clear_results(self):
        self._reset_results()
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self.btn_export.setEnabled(False)
        self.status_label.setText("已清空结果")

    # ================== 历史记录 ==================
    def refresh_history(self):
        rows = fetch_records(limit=200)
        self.history_table.setRowCount(0)
        for r in rows:
            row = self.history_table.rowCount()
            self.history_table.insertRow(row)
            # r = (id, created_at, model, conf, iou, image_count, defect_count, avg_cost)
            values = [r[1], r[2], r[5], r[6], "{:.1f}".format(r[7])]
            for col, val in enumerate(values):
                self.history_table.setItem(row, col, QTableWidgetItem(str(val)))

    def clear_history(self):
        if (
            QMessageBox.question(
                self, "确认", "确定要清空全部历史记录吗？", QMessageBox.Yes | QMessageBox.No
            )
            == QMessageBox.Yes
        ):
            clear_records()
            self.refresh_history()

    # ================== 显示与窗口 ==================
    def _rescale_display(self):
        if self._raw_pixmap is None:
            return
        w = max(self.img_label.width() - 8, 100)
        h = max(self.img_label.height() - 8, 100)
        self.img_label.setPixmap(
            self._raw_pixmap.scaled(
                w, h, Qt.KeepAspectRatio, Qt.SmoothTransformation
            )
        )

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._rescale_display()

    def closeEvent(self, event):
        if self.worker is not None and self.worker.isRunning():
            self.worker.stop()
            self.worker.wait(2000)
        event.accept()
