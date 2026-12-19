"""命令行入口: 对视频/摄像头/图片序列执行车辆自动计数并生成报表.

示例:
  python cli.py --source demo/traffic_test.mp4 --out outputs/demo
  python cli.py --source 0 --line 0,220,640,220 --conf 0.35 --tracker botsort.yaml
  python cli.py --source demo/traffic_test.mp4 --config configs/default.yaml --no-video
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.pipeline import Config, VehicleCountingPipeline

BASE = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description="基于 Ultralytics YOLO 的车辆自动计数与流量分析")
    p.add_argument("--source", required=True, help="视频文件 / 图片目录 / 摄像头编号 (0)")
    p.add_argument("--out", default="outputs/result", help="输出目录")
    p.add_argument("--config", default=None, help="YAML 配置文件")
    p.add_argument("--model", default=None, help="权重路径, 默认 weights/yolo11n.pt")
    p.add_argument("--tracker", default=None, help="bytetrack.yaml / botsort.yaml / ...")
    p.add_argument("--conf", type=float, default=None)
    p.add_argument("--imgsz", type=int, default=None)
    p.add_argument("--device", default=None, help="cpu / 0 / cuda:0")
    p.add_argument("--line", default=None, help="检测线 x1,y1,x2,y2 (默认自动水平线)")
    p.add_argument("--line-ratio", type=float, default=None, help="自动水平线的高度比例 0~1")
    p.add_argument("--forward-label", default=None)
    p.add_argument("--backward-label", default=None)
    p.add_argument("--cooldown", type=int, default=None, help="同 ID 同方向冷却帧数")
    p.add_argument("--max-frames", type=int, default=None, help="只处理前 N 帧 (调试用)")
    p.add_argument("--no-video", action="store_true", help="不输出标注视频")
    a = p.parse_args()

    cfg = Config.from_yaml(BASE / a.config) if a.config else (Config.from_yaml(BASE / "configs/default.yaml")
                                                               if (BASE / "configs/default.yaml").exists() else Config())
    for key, val in {"model": a.model, "tracker": a.tracker, "conf": a.conf, "imgsz": a.imgsz,
                     "device": a.device, "line_ratio": a.line_ratio, "forward_label": a.forward_label,
                     "backward_label": a.backward_label, "cooldown_frames": a.cooldown,
                     "max_frames": a.max_frames}.items():
        if val is not None:
            setattr(cfg, key, val)
    if a.line:
        cfg.line = tuple(float(v) for v in a.line.split(","))
    if a.no_video:
        cfg.save_video = False

    src = a.source if a.source.isdigit() else str((BASE / a.source) if not Path(a.source).is_absolute() else a.source)
    print(f"[配置] model={cfg.model} tracker={cfg.tracker} conf={cfg.conf} classes={list(cfg.classes)}")

    def progress(s):
        if s.get("done"):
            return
        tot = s["total"] or 0
        print(f"\r  帧 {s['frame']:4d}/{tot:<5d} 已计数 {s['count']:3d}  {s['proc_fps']:5.1f} fps", end="")

    pipe = VehicleCountingPipeline(cfg, BASE)
    result = pipe.run(src, (BASE / a.out) if not Path(a.out).is_absolute() else Path(a.out), progress_cb=progress)
    print("\n" + "=" * 62)
    print(f"总计数: {result['summary']['total_vehicles']}   "
          f"IN/OUT: {result['summary']['by_direction'].get('forward', 0)}/"
          f"{result['summary']['by_direction'].get('backward', 0)}")
    print("车型:", result["summary"]["by_class"])
    print(f"耗时 {result['meta']['elapsed_s']}s, 处理速度 {result['meta']['processing_fps']} fps")
    print("输出:")
    for k, v in result["paths"].items():
        if v:
            print("  ", k, "->", v)
    for c in result["charts"]:
        print("   chart ->", c)
    print("=" * 62)


if __name__ == "__main__":
    main()
