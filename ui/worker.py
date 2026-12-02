# -*- coding: utf-8 -*-
"""后台线程：界面线程只负责显示，模型推理全部放在 QThread 里执行，避免界面卡死。"""
import time

import cv2
from PyQt5.QtCore import QThread, pyqtSignal

from core.detector import imread_unicode


class ImageWorker(QThread):
    """单张图片 / 批量文件夹检测。"""

    progress = pyqtSignal(int, int)  # 当前序号, 总数
    one_done = pyqtSignal(str, object, list, float)  # 路径, BGR图, 结果, 耗时ms
    failed = pyqtSignal(str)
    finished_all = pyqtSignal(list)  # [{"path":..., "boxes":..., "cost":...}]

    def __init__(self, detector, paths, conf, iou):
        super().__init__()
        self.detector = detector
        self.paths = list(paths)
        self.conf = float(conf)
        self.iou = float(iou)
        self._stop = False

    def stop(self):
        self._stop = True

    def run(self):
        summary = []
        total = len(self.paths)
        for i, path in enumerate(self.paths, 1):
            if self._stop:
                break
            img = imread_unicode(path)
            if img is None:
                self.failed.emit("无法读取图片：{}".format(path))
                self.progress.emit(i, total)
                continue
            try:
                boxes, cost = self.detector.predict(img, self.conf, self.iou)
            except Exception as exc:  # 单张失败不影响整批
                self.failed.emit("{} 检测失败：{}".format(path, exc))
                self.progress.emit(i, total)
                continue
            self.one_done.emit(path, img, boxes, cost)
            summary.append({"path": path, "boxes": boxes, "cost": cost})
            self.progress.emit(i, total)
        self.finished_all.emit(summary)


class VideoWorker(QThread):
    """视频逐帧检测。"""

    frame_ready = pyqtSignal(object, list, float, int)  # 帧, 结果, fps, 帧号
    failed = pyqtSignal(str)
    finished_all = pyqtSignal()

    def __init__(self, detector, video_path, conf, iou, every=1):
        super().__init__()
        self.detector = detector
        self.video_path = video_path
        self.conf = float(conf)
        self.iou = float(iou)
        self.every = max(1, int(every))
        self._stop = False

    def stop(self):
        self._stop = True

    def run(self):
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            self.failed.emit(
                "无法打开视频：{}\n提示：Windows 下 cv2 对中文路径支持不好，"
                "请把视频改成英文路径再试。".format(self.video_path)
            )
            self.finished_all.emit()
            return

        index = 0
        last_t = time.time()
        try:
            while not self._stop:
                ok, frame = cap.read()
                if not ok:
                    break
                if index % self.every == 0:
                    try:
                        boxes, _ = self.detector.predict(frame, self.conf, self.iou)
                    except Exception as exc:
                        self.failed.emit("视频帧检测失败：{}".format(exc))
                        break
                    now = time.time()
                    dt = now - last_t
                    last_t = now
                    fps = 1.0 / dt if dt > 0 else 0.0
                    self.frame_ready.emit(frame, boxes, fps, index)
                index += 1
        finally:
            cap.release()
            self.finished_all.emit()
