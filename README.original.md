# 输电线路缺陷检测系统（YOLOv8）

本科毕业设计「基于改进 YOLOv8 的输电线路缺陷检测系统设计与实现」的系统部分骨架。
拿到的是一套**能直接跑起来**的桌面程序：打开图片 → 检测 → 画框 → 出表格 → 导 Excel，
你要做的只是把 `models/` 里的权重换成自己训练的 `best.pt`，再把界面按论文需求小改。

---

## 一、已实现的功能

| 模块 | 功能 |
|---|---|
| 单图检测 | 打开图片、检测、显示检测框与置信度、保存结果图 |
| 批量检测 | 选择文件夹（含子目录），进度条 + 逐张处理，可中途停止 |
| 视频检测 | 逐帧推理，实时显示帧号与 FPS |
| 参数调节 | 置信度阈值、IoU 阈值可调（论文里能讲） |
| 模型切换 | 下拉框切换 `models/` 下的任意 `.pt`，用来对比改进模型与原模型 |
| 结果导出 | 导出 Excel：`检测明细` + `类别统计` 两个工作表 |
| 历史记录 | SQLite 存每次检测（模型、图像数、缺陷数、平均耗时），可回看、可清空 |
| 性能信息 | 状态栏显示图像数、缺陷数、平均单张耗时 |

> 论文第 5 章可以直接按「需求分析 → 总体架构 → 模块设计 → 界面实现 → 功能测试」的顺序，
> 把上面这张表扩写成一节一节。

---

## 二、目录结构

```
transmission-line-defect-system/
├── main.py                 程序入口
├── run.bat                 Windows 一键启动
├── requirements.txt        依赖
├── core/
│   └── detector.py         推理层：模型加载 / 推理 / 画框（界面和脚本共用）
├── ui/
│   ├── main_window.py      主界面
│   └── worker.py           后台线程（推理不阻塞界面）
├── utils/
│   ├── db.py               SQLite 历史记录
│   └── excel_export.py     Excel 报表
├── models/                 放 .pt 权重（见目录内说明）
└── data/                   自动生成，存 history.db
```

**分层的好处**：想写实验脚本做批量评测，直接 `from core.detector import Detector`，
不用碰界面代码；论文里画架构图也有现成的分层依据。

---

## 三、环境准备

推荐 Python 3.10 ~ 3.13。

```bash
# 1) 先装 PyTorch（按自己的显卡选版本，没有 N 卡就用 CPU 版）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
# 没有显卡：
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# 2) 装其余依赖
pip install -r requirements.txt
```

---

## 四、运行

```bash
python main.py
```

或者双击 `run.bat`。

**第一次运行**：如果 `models/` 是空的，程序会用 `yolov8n.pt`（自动联网下载）。
它检测的是 COCO 的 80 类（人、车、狗…），只是用来**验证流程通不通**，
真正做输电线路缺陷时请放入自己训练的 `best.pt`。

---

## 五、使用流程

1. `models/` 放入 `best.pt` → 程序启动自动加载 → 左下角显示设备（cuda 或 cpu）
2. 点「打开图片」或「打开文件夹」
3. 调置信度（默认 0.25）、IoU（默认 0.45）
4. 点「开始检测」
5. 右侧看明细，底部看耗时；需要留存就「保存结果图」「导出 Excel 报表」()

---

## 六、换成自己的模型

1. 把训练好的权重放到 `models/best.pt`；
2. 重启程序，或在下拉框里切换；
3. 类别名会自动从权重里读取——**训练时 `data.yaml` 的 `names` 建议用英文或拼音**，
   因为界面画框用的是 OpenCV，中文会显示成 `???`。

---

## 七、训练自己的模型（可选，用于做完前面的算法部分）

数据集目录（YOLO 格式）：

```
datasets/power/
├── images/
│   ├── train/  ...
│   └── val/    ...
├── labels/
│   ├── train/  ...
│   └── val/    ...
└── power.yaml
```

`power.yaml`：

```yaml
path: ./datasets/power
train: images/train
val: images/val
names:
  0: insulator_broken
  1: damper_slip
  2: bird_nest
```

训练命令：

```bash
yolo detect train data=datasets/power/power.yaml model=yolov8n.pt epochs=100 imgsz=640 batch=16
```

训练完把 `runs/detect/train/weights/best.pt` 复制到本项目 `models/` 下即可。

---

## 八、常见问题

| 问题 | 原因 / 解决 |
|---|---|
| 启动报 `No module named 'PyQt5'` | 没装依赖，`pip install -r requirements.txt` |
| 报 `No module named 'ultralytics'` | 同上；或装完没换解释器（PyCharm 检查 Project Interpreter） |
| `OSError [WinError 1114] c10.dll 初始化失败` | Windows 下 **PyQt5 比 torch 先加载**导致，必须 `import torch` 在 `import PyQt5` 之前。本项目 `main.py` 和 `ui/main_window.py` 已处理，自己写脚本时也要注意顺序 |
| `NotImplementedError: torchvision::nms ... CUDA backend` | torch 是 CUDA 版而 torchvision 是 CPU 版。装匹配版本：<br>`pip install --no-deps --force-reinstall --index-url https://download.pytorch.org/whl/cu126 torchvision==0.29.1+cu126` |
| 中文路径图片读不出来 | 已用 `imdecode` 处理；若仍失败检查文件是否损坏 |
| 视频打不开 | Windows 下 `cv2.VideoCapture` 对中文路径支持差，**把视频改成英文路径** |
| 界面卡住不动 | 确认推理跑在 `ImageWorker`/`VideoWorker` 线程里，别在按钮回调里直接 `predict` |
| 每张图都很慢 | 检查是否每次检测都重新 `YOLO()`；本程序在启动时只加载一次 |
| CUDA out of memory | 调小 `batch`，或改用 `yolov8n`；推理时把图片缩小 |
| 权重下载很慢 / 卡住 | 用镜像手动下载后放进 `models/`：<br>`https://ghproxy.net/https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt` |
| 打包成 exe 后找不到模型 | 用 PyInstaller 时加 `--add-data "models;models"`，代码里用 `sys._MEIPASS` 拼路径 |

> 本项目验证过的环境：Python 3.13.15 / ultralytics 8.4.210 /
> torch 2.14.1+cu126 / torchvision 0.29.1+cu126 / PyQt5 5.15 / Windows 11。
> 论文「实验环境」一节可以直接写这一行。

---

## 九、和论文的对应关系

| 论文章节 | 本程序对应 |
|---|---|
| 3.1 算法总体设计 | `core/detector.py` 的推理流程 |
| 4.x 实验结果 | 批量检测 + 导出 Excel 里的指标数据 |
| 5.1 需求分析 | 上面的功能表 |
| 5.2 总体架构 | `core / ui / utils` 三层 + 线程隔离 |
| 5.3 模块设计 | `Detector` 类、`ImageWorker`、`VideoWorker` |
| 5.4 界面实现 | 各界面截图 |
| 5.5 功能测试 | 手动逐项点一遍，记录「输入-预期-实际」 |

---

## 十、后续可加的加分项

- [ ] 检测结果叠加缺陷热力图（Grad-CAM），答辩很加分
- [ ] 缺陷严重程度分级（面积占比 / 置信度分级）
- [ ] Web 远程检测（Flask + 简单页面），与桌面端共用 `Detector`
- [ ] 模型对比页：同一张图分别用 `yolov8n.pt` 和 `best.pt` 检测，并排显示
- [ ] 打包 exe（PyInstaller），答辩时插 U 盘就能跑
