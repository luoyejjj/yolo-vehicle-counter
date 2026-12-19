"""计数结果导出: 逐车 CSV、汇总 JSON、Markdown 摘要与统计图表."""
from __future__ import annotations

import csv
import json
from pathlib import Path

from .counter import VehicleCounter


def write_events_csv(counter: VehicleCounter, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["frame", "timestamp_s", "track_id", "class", "direction", "direction_label",
              "confidence", "crossing_x", "crossing_y", "speed_px_s"]
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for e in counter.events:
            d = e.as_dict()
            w.writerow({
                "frame": d["frame"], "timestamp_s": d["timestamp_s"], "track_id": d["track_id"],
                "class": d["class"], "direction": d["direction"], "direction_label": d["direction_label"],
                "confidence": d["confidence"], "crossing_x": d["crossing_point"][0],
                "crossing_y": d["crossing_point"][1], "speed_px_s": d["speed_px_s"],
            })
    return path


def write_summary_json(counter: VehicleCounter, path: Path, extra: dict | None = None) -> Path:
    path = Path(path)
    data = counter.summary()
    if extra:
        data.update(extra)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def write_markdown(counter: VehicleCounter, path: Path, extra: dict | None = None) -> Path:
    path = Path(path)
    s = counter.summary()
    lines = ["# 车辆自动计数结果", "", f"- 累计越线车辆: **{s['total_vehicles']}**",
             f"- 正向 / 反向: {s['by_direction'].get('forward', 0)} / {s['by_direction'].get('backward', 0)}",
             f"- 出现过的轨迹 ID 数: {s['unique_track_ids']}",
             f"- 平均像素速度: {s['avg_speed_px_s']} px/s (未标定, 仅作相对比较)", "",
             "## 车型分布", "", "| 车型 | 正向 | 反向 | 合计 |", "| --- | ---: | ---: | ---: |"]
    for name, d in sorted(s["by_class_direction"].items()):
        f, b = d.get("forward", 0), d.get("backward", 0)
        lines.append(f"| {name} | {f} | {b} | {f + b} |")
    lines += ["", "## 每 5 秒流量", "", "| 时段(s) | 正向 | 反向 | 合计 |", "| --- | ---: | ---: | ---: |"]
    for b in s["timeline_5s"]:
        lines.append(f"| {b['start_s']}~{b['end_s']} | {b['forward']} | {b['backward']} | {b['total']} |")
    lines += ["", "## 逐车事件", "", "| # | 时间(s) | ID | 车型 | 方向 | 置信度 | 交点 |",
              "| ---: | ---: | ---: | --- | --- | ---: | --- |"]
    for i, e in enumerate(counter.events, 1):
        d = e.as_dict()
        lines.append(f"| {i} | {d['timestamp_s']} | {d['track_id']} | {d['class']} | "
                     f"{d['direction_label']} | {d['confidence']} | "
                     f"({d['crossing_point'][0]}, {d['crossing_point'][1]}) |")
    if extra:
        lines += ["", "## 运行参数", ""]
        for k, v in extra.items():
            lines.append(f"- {k}: `{v}`")
    lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def write_charts(counter: VehicleCounter, out_dir: Path) -> list[Path]:
    """生成时间流量柱状图与车型分布图, 失败时返回空列表 (matplotlib 可选)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return []
    made = []
    tl = counter.timeline()
    if tl:
        fig, ax = plt.subplots(figsize=(8, 3.6))
        x = [b["start_s"] for b in tl]
        ax.bar([v - 0.9 for v in x], [b["forward"] for b in tl], width=1.8,
               label="forward", color="#e45756")
        ax.bar([v + 0.9 for v in x], [b["backward"] for b in tl], width=1.8,
               label="backward", color="#4c78a8")
        ax.set_xlabel("time (s)"); ax.set_ylabel("vehicles / 5s")
        ax.set_title("Traffic flow over time"); ax.legend(); fig.tight_layout()
        p = out_dir / "flow_timeline.png"; fig.savefig(p, dpi=130); plt.close(fig); made.append(p)
    by = counter.by_class()
    if by:
        fig, ax = plt.subplots(figsize=(5, 3.6))
        ax.bar(list(by.keys()), list(by.values()), color=["#f58518", "#54a24b", "#b279a2", "#72b7b2"][:len(by)])
        ax.set_ylabel("count"); ax.set_title("Vehicle class distribution"); fig.tight_layout()
        p = out_dir / "class_distribution.png"; fig.savefig(p, dpi=130); plt.close(fig); made.append(p)
    return made
