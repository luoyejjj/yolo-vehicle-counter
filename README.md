# YOLO 车辆自动计数与流量分析系统

> 课程实验项目 · 基于 [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) 的功能扩展
> 方向：**目标检测（YOLO11 + ByteTrack 多目标跟踪）→ 车辆自动计数系统**

在原项目的 `model.predict()` / `model.track()` 之上，实现了带**虚拟检测线的越线计数、方向判别、车型分类、时段流量统计、逐车事件报表、标注视频、Web 交互界面**，而不是只跑官方示例。所有代码、演示素材、实验报告均在本仓库内。

---

## 1. 功能特性

| 能力 | 说明 |
| --- | --- |
| 目标检测 + 跟踪 | YOLO11n (`yolo11n.pt`) + ByteTrack / BoT-SORT，`model.track(..., persist=True)` 逐帧推理 |
| 虚拟检测线计数 | 任意倾斜线段；用轨迹质心的有符号侧 + 线段交点判定越线，只对交点落在线段内的目标计数 |
| 方向判别 | 依据线段法向：负侧→正侧 = 正向(IN)，反之 = 反向(OUT)，标签可配置 |
| 抗重复计数 | 死区(dead zone) + 连续帧确认 + 同 ID 同方向冷却帧 + 最短轨迹长度 |
| 多维统计 | 车型(car/bus/truck/motorcycle)、方向、每 5 秒流量、峰值时段、像素速度估计 |
| 结果输出 | 标注视频 mp4、越线事件 CSV、汇总 JSON、Markdown 报表、流量/车型图表、演示 GIF |
| 使用方式 | 命令行 `cli.py`、Flask Web 界面 `app/web.py`、可导入的 `src` 包 |
| 可复现评测 | 带精确真值的合成车流视频 + 自动评测脚本 + 消融实验 + 9 个单元测试 |

### 相对原项目的扩展点

| 原项目能力 | 本项目的扩展 |
| --- | --- |
| `results[0].plot()` 画检测框 | 自建 `Overlay`：检测框/ID/置信度 + 检测线与方向箭头 + 实时 HUD + 越线闪烁提示 |
| `boxes.id` 只提供跨帧 ID | 为每个 ID 维护 `TrackState`：质心历史、侧状态、锚点、计数冷却，形成可判定"跨线事件"的状态机 |
| 官方 `solutions.ObjectCounter` 黑盒计数 | 自研 `VirtualLine` + `VehicleCounter`，支持任意方向线段、交点约束、死区/确认/冷却三级抑制，并有单元测试 |
| 无业务报表 | CSV / JSON / Markdown / 时间柱状图 / 车型分布图 / 真值比对评测 |
| 命令行示例 | 完整 CLI + 上传式 Web 界面（含进度轮询与结果下载） |

---

## 2. 环境配置（Windows 11 / Python 3.13 验证通过）

```bash
# 1) 独立虚拟环境
python -m venv .venv
.venv\Scripts\activate

# 2) 依赖
pip install -r requirements.txt

# 3) 权重：官方 yolo11n.pt（约 5.6 MB）已随仓库放在 weights/，如需重新下载：
curl -L -C - -o weights/yolo11n.pt \
  https://ghproxy.net/https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt
# 也可直接让 ultralytics 自动下载： YOLO("yolo11n.pt")
```

已验证版本：`ultralytics 8.4.240` / `torch 2.15.0` / `opencv-python 5.1.0.95` / `numpy 2.5.5` / `lap 0.5.14` / `Python 3.13.14` / CPU。

**验证原项目成功运行：**

```bash
python scripts/run_official_demo.py
# 输出: bus 0.940, person 0.888 ...; 生成 outputs/baseline/official_predict.jpg
```

---

## 3. 快速开始

```bash
# 生成带真值的合成车流视频（精灵图来自真实照片，已随仓库提供）
python scripts/make_test_video.py

# 命令行计数（垂直检测线 x=320，自下向上定义法向 -> 右行=IN，左行=OUT）
python cli.py --source demo/traffic_test.mp4 --line 320,350,320,10 --out outputs/demo

# 定量评测 + 消融实验
python scripts/evaluate.py
python scripts/evaluate.py --ablation

# 单元测试
python -m unittest discover -s tests -v

# Web 界面
python app/web.py           # http://127.0.0.1:5000
```

Web 界面支持上传自己的视频或用内置示例，配置 conf / tracker / 检测线，后台处理后在线播放标注视频并下载 CSV、JSON、Markdown 报告。

### 检测线方向规则

`line = (x1,y1) → (x2,y2)`，切向 `t`，法向 `n = (-t.y, t.x)`；法向所指一侧为正侧。
质心由负侧到正侧记为 `forward`（标签 `IN`），反之为 `backward`（`OUT`）。
水平自动线 `(0.04W, 0.62H) → (0.96W, 0.62H)` 的法向朝下，适合俯视纵向车流；示例中竖直线 `(320,350) → (320,10)` 的法向朝右，适合横向车流。

---

## 4. 目录结构

```
├── cli.py                      # 命令行入口
├── configs/default.yaml        # 全部可调参数
├── requirements.txt
├── src/
│   ├── counter.py              # VirtualLine / VehicleCounter / 事件与统计（纯逻辑，无模型依赖）
│   ├── pipeline.py              # YOLO.track -> 计数 -> 可视化 -> 报表
│   ├── visualize.py             # 自建 HUD 叠加层
│   └── report.py                # CSV / JSON / Markdown / matplotlib 图表
├── app/web.py                   # Flask 上传式界面
├── scripts/
│   ├── run_official_demo.py      # 复现官方 Predict/Track 示例
│   ├── make_test_video.py        # 生成带真值的合成车流视频
│   └── evaluate.py               # 精确率/召回率/F1 + 消融实验
├── tests/test_counter.py        # 9 个单元测试
├── assets/sprites/*.png          # 由 YOLO 从真实照片裁剪的车辆精灵图
├── weights/yolo11n.pt           # 官方权重随仓库提供, 开箱即用
├── demo/                        # 测试视频、真值、运行演示 GIF / 截图
├── report/实验报告.md            # 完整实验报告
└── outputs/                    # 运行结果（.gitignore 忽略）
```

---

## 5. 输出文件说明

| 文件 | 内容 |
| --- | --- |
| `annotated.mp4` | 带框、ID、检测线、HUD、越线提示的完整标注视频 |
| `events.csv` | 逐车越线事件：帧号/时间/ID/车型/方向/置信度/交点/像素速度 |
| `summary.json` | 总计数、方向/车型分布、每 5 秒流量、峰值时段、平均速度、运行参数 |
| `result.md` | 可读报表 |
| `flow_timeline.png`, `class_distribution.png` | 统计图表 |
| `preview.gif`, `frame_event_*.jpg` | 运行演示素材 |

---

## 6. 实验结果摘要

在 640×360@20fps、16 秒、12 辆真实照片精灵车的合成车流上（真值已知）：**Precision / Recall / F1 = 1.000 / 1.000 / 1.000**，越线时刻误差 1.83 帧，方向判别 6/6 完全一致，车型 car 10 / bus 2 完全正确。详细指标、误差分析、消融实验与截图见 [`report/实验报告.md`](report/实验报告.md)。

运行速度：CPU（无 GPU）**27.29 fps**，快于视频源 20 fps，可近实时处理。

---

## 7. 已知限制

- 速度为像素/秒的相对量，未做相机标定，不能直接换算 km/h；真实道路需透视变换标定。
- 严重遮挡或 ID 切换会影响计数，可换 `botsort.yaml` 或增大 `track_buffer`。
- 合成评测集的车辆贴图存在轻微拼贴痕迹，与真实监控画面仍有域差异；在真实卡口视频上的表现需另行验证。
- 模型与权重来自 Ultralytics（AGPL-3.0），商用需注意其许可；本项目自写的扩展代码可独立使用。

## 8. 参考

- 原项目：https://github.com/ultralytics/ultralytics
- 官方文档 Quickstart / Predict / Track：https://docs.ultralytics.com/quickstart/ , https://docs.ultralytics.com/modes/track/
- 权重发布页：https://github.com/ultralytics/assets/releases
