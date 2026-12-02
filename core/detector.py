# -*- coding: utf-8 -*-
"""推理层：模型加载、推理、画框。

UI 层和命令行脚本都只调用这一层，保证「界面里跑的结果」和「论文里的实验」
用的是同一套代码。
"""
import os
import time

import cv2
import numpy as np

try:
    from ultralytics import YOLO
except ImportError:  # 没有安装时也能 import 本模块，UI 会给出友好提示
    YOLO = None

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "models")


def imread_unicode(path):
    """cv2.imread 遇到中文路径会返回 None，用 imdecode 绕开。"""
    data = np.fromfile(path, dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite_unicode(path, img):
    """同样支持中文路径的保存。"""
    ext = os.path.splitext(path)[1] or ".jpg"
    ok, buf = cv2.imencode(ext, img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    if not ok:
        return False
    buf.tofile(path)
    return True


def list_weights():
    """扫描 models 目录下所有 .pt 权重。"""
    if not os.path.isdir(MODEL_DIR):
        return []
    return sorted(
        os.path.join(MODEL_DIR, f)
        for f in os.listdir(MODEL_DIR)
        if f.lower().endswith(".pt")
    )


class Detector:
    """对 ultralytics YOLO 的薄封装。

    关键点：模型在 __init__ 里只加载一次。每次检测都重新 YOLO() 会让单张图
    多等 1~3 秒，这是新手最常见的性能问题。
    """

    def __init__(self, weight=None):
        if YOLO is None:
            raise RuntimeError("未检测到 ultralytics，请先执行：pip install ultralytics")
        self.weight = weight or self._default_weight()
        self.model = YOLO(self.weight)
        self.device = self._pick_device()

    # ---------- 内部工具 ----------
    @staticmethod
    def _pick_device():
        """优先用 GPU，但要先确认 torchvision 的 CUDA 算子可用。

        torch 是 CUDA 版、torchvision 却是 CPU 版是很常见的环境问题，此时
        torch.cuda.is_available() 为 True，但 NMS 跑到 GPU 上会直接抛
        NotImplementedError。这里做一次真实探测，不通过就自动退回 CPU。
        """
        try:
            import torch

            if not torch.cuda.is_available():
                return "cpu"
            try:
                import torchvision

                boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0]], device="cuda")
                scores = torch.tensor([0.9], device="cuda")
                torchvision.ops.nms(boxes, scores, 0.5)
                return "0"
            except Exception:
                return "cpu"
        except Exception:
            return "cpu"

    @staticmethod
    def _default_weight():
        """优先用 models/best.pt，其次 models/yolov8n.pt，最后用在线权重。"""
        local = list_weights()
        for path in local:
            if os.path.basename(path).lower() == "best.pt":
                return path
        if local:
            return local[0]
        return "yolov8n.pt"  # ultralytics 会自动下载，仅用于先跑通流程

    # ---------- 对外接口 ----------
    @property
    def names(self):
        """类别名映射 {id: name}"""
        return self.model.names

    def predict(self, img_bgr, conf=0.25, iou=0.45):
        """输入 BGR 图像，返回 (结果列表, 耗时毫秒)。

        结果列表每项：{"xyxy": (x1, y1, x2, y2), "conf": float, "cls": int, "name": str}
        """
        t0 = time.perf_counter()
        results = self.model.predict(
            img_bgr,
            conf=float(conf),
            iou=float(iou),
            device=self.device,
            verbose=False,
        )
        cost_ms = (time.perf_counter() - t0) * 1000.0

        boxes = []
        if results:
            r = results[0]
            if r.boxes is not None and len(r.boxes) > 0:
                xyxy = r.boxes.xyxy.cpu().numpy()
                confs = r.boxes.conf.cpu().numpy()
                clss = r.boxes.cls.cpu().numpy().astype(int)
                for i in range(len(xyxy)):
                    cls_id = int(clss[i])
                    boxes.append(
                        {
                            "xyxy": tuple(int(v) for v in xyxy[i]),
                            "conf": float(confs[i]),
                            "cls": cls_id,
                            "name": str(r.names.get(cls_id, cls_id)),
                        }
                    )
        return boxes, cost_ms

    @staticmethod
    def draw(img_bgr, boxes):
        """把检测框画到图像上，返回新图（不修改原图）。"""
        vis = img_bgr.copy()
        for b in boxes:
            x1, y1, x2, y2 = b["xyxy"]
            color = (0, 0, 255)
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)

            label = "{} {:.2f}".format(b["name"], b["conf"])
            (tw, th), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
            )
            top = max(0, y1 - th - baseline - 4)
            cv2.rectangle(vis, (x1, top), (x1 + tw + 4, y1), color, -1)
            cv2.putText(
                vis,
                label,
                (x1 + 2, max(th + 2, y1 - baseline - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )
        return vis
