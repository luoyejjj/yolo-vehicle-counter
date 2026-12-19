"""对合成车流评测集做定量评测与消融实验.

用法:
  python scripts/evaluate.py                 # 评测 outputs/demo/events.csv
  python scripts/evaluate.py --ablation    # 追加 conf / tracker 消融实验
输出: outputs/evaluation/evaluation.json, outputs/evaluation/ablation.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))


def load_events(csv_path: Path) -> list[dict]:
    with csv_path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def evaluate(events: list[dict], gt: dict, tol_frames: int = 15) -> dict:
    vehicles = [v for v in gt["vehicles"] if v.get("crosses_in_video", True)]
    # 贪心一对一匹配: 优先时间最近且方向一致的真值车辆
    used_g, used_p = set(), set()
    matches = []
    pairs = []
    for i, e in enumerate(events):
        for j, v in enumerate(vehicles):
            if j in used_g or e["direction"] != v["gt_direction"]:
                continue
            d = abs(float(e["frame"]) - v["gt_cross_frame"])
            if d <= tol_frames:
                pairs.append((d, i, j))
    for d, i, j in sorted(pairs):
        if i in used_p or j in used_g:
            continue
        used_p.add(i); used_g.add(j)
        e, v = events[i], vehicles[j]
        matches.append({"frame_err": d, "direction_ok": True,
                        "class_ok": e["class"] == v["cls"],
                        "pred": e, "gt": {k: x for k, x in v.items() if k != "img"}})
    tp = len(matches)
    fp = len(events) - tp
    fn = len(vehicles) - tp
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {
        "tolerance_frames": tol_frames,
        "tolerance_seconds": round(tol_frames / gt["fps"], 2),
        "gt_total": len(vehicles), "pred_total": len(events),
        "TP": tp, "FP": fp, "FN": fn,
        "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4),
        "count_error": len(events) - len(vehicles),
        "count_abs_error_pct": round(abs(len(events) - len(vehicles)) / len(vehicles) * 100, 2),
        "mean_crossing_frame_error": round(sum(m["frame_err"] for m in matches) / tp, 2) if tp else None,
        "class_accuracy_on_matched": round(sum(m["class_ok"] for m in matches) / tp, 4) if tp else None,
        "direction_accuracy_on_matched": 1.0 if tp else None,
        "false_positives": [e for i, e in enumerate(events) if i not in used_p],
        "missed_vehicles": [v["id"] for j, v in enumerate(vehicles) if j not in used_g],
        "matches": matches,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", default="outputs/demo/events.csv")
    ap.add_argument("--ablation", action="store_true")
    a = ap.parse_args()
    gt = json.loads((BASE / "demo" / "ground_truth.json").read_text(encoding="utf-8"))
    outdir = BASE / "outputs" / "evaluation"
    outdir.mkdir(parents=True, exist_ok=True)
    res = evaluate(load_events(BASE / a.events), gt)
    (outdir / "evaluation.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"GT={res['gt_total']} PRED={res['pred_total']} TP={res['TP']} FP={res['FP']} FN={res['FN']}")
    print(f"Precision={res['precision']} Recall={res['recall']} F1={res['f1']} "
          f"计数误差={res['count_error']} 越线时刻MAE={res['mean_crossing_frame_error']}帧 "
          f"车型准确率={res['class_accuracy_on_matched']}")
    print("漏检车辆 ID:", res["missed_vehicles"], "误报数:", len(res["false_positives"]))

    if a.ablation:
        from src.pipeline import Config, VehicleCountingPipeline
        rows = []
        cases = [
            ("conf=0.20", {"conf": 0.20}), ("conf=0.30 (默认)", {"conf": 0.30}),
            ("conf=0.50", {"conf": 0.50}), ("conf=0.70", {"conf": 0.70}),
            ("BoT-SORT", {"tracker": "botsort.yaml"}),
            ("无冷却帧", {"cooldown_frames": 0}),
            ("无死区/无确认", {"dead_zone": 0.0, "stable_frames": 1}),
        ]
        for name, over in cases:
            cfg = Config.from_yaml(BASE / "configs" / "default.yaml")
            cfg.line = tuple(gt["counting_line"])
            cfg.save_video = False
            for k, v in over.items():
                setattr(cfg, k, v)
            tag = "".join(ch if ch.isalnum() else "_" for ch in name)
            r = VehicleCountingPipeline(cfg, BASE).run(BASE / gt["video"], outdir / ("tmp_" + tag))
            ev = [{"frame": str(e["frame"]), "direction": e["direction"], "class": e["class"]} for e in r["events"]]
            m = evaluate(ev, gt)
            rows.append({"设置": name, "预测数": m["pred_total"], "TP": m["TP"], "FP": m["FP"], "FN": m["FN"],
                         "Precision": m["precision"], "Recall": m["recall"], "F1": m["f1"],
                         "处理fps": r["meta"]["processing_fps"]})
            print(" ", name, "F1=", m["f1"], "fps=", r["meta"]["processing_fps"])
        with (outdir / "ablation.csv").open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)
        print("消融结果 ->", outdir / "ablation.csv")


if __name__ == "__main__":
    main()
