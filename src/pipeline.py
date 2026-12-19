"""YOLO 检测/跟踪 -> 越线计数 -> 可视化 -> 报表的完整流水线."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from .counter import Detection, VehicleCounter, VirtualLine
from .report import write_charts, write_events_csv, write_markdown, write_summary_json
from .visualize import Overlay

COCO_VEHICLES = ("car", "motorcycle", "bus", "truck")


@dataclass
class Config:
    model: str = "weights/yolo11n.pt"
    tracker: str = "bytetrack.yaml"
    conf: float = 0.30
    iou: float = 0.5
    imgsz: int = 640
    device: str = "cpu"
    classes: tuple[str, ...] = COCO_VEHICLES
    line: tuple[float, float, float, float] | None = None  # x1,y1,x2,y2; None=自动水平线
    line_ratio: float = 0.62
    forward_label: str = "IN"
    backward_label: str = "OUT"
    dead_zone: float = 4.0
    stable_frames: int = 2
    cooldown_frames: int = 15
    line_margin: float = 20.0
    save_video: bool = True
    max_frames: int = 0  # 0 = 全部
    progress_every: int = 10

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Config":
        import yaml  # PyYAML 由 ultralytics 间接安装
        d = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        if "line" in d and d["line"] is not None:
            d["line"] = tuple(d["line"])
        if "classes" in d and d["classes"] is not None:
            d["classes"] = tuple(d["classes"])
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


def auto_line(w: int, h: int, ratio: float = 0.62) -> tuple[float, float, float, float]:
    y = h * ratio
    return (0.04 * w, y, 0.96 * w, y)  # 从左到右, 法向指向下 => 下行为 forward


class VehicleCountingPipeline:
    def __init__(self, cfg: Config, base_dir: Path | None = None):
        from ultralytics import YOLO

        self.cfg = cfg
        self.base = Path(base_dir) if base_dir else Path(__file__).resolve().parents[1]
        model_path = Path(cfg.model)
        if not model_path.is_absolute():
            model_path = self.base / model_path
        self.model = YOLO(str(model_path))
        self.names = self.model.names
        self.class_ids = [i for i, n in self.names.items() if n in cfg.classes]
        if not self.class_ids:
            raise ValueError(f"模型类别中没有找到 {cfg.classes}")

    def _detections(self, result) -> list[Detection]:
        boxes = result.boxes
        ids = boxes.id
        if ids is None:
            return []
        ids = ids.int().cpu().tolist()
        cls = boxes.cls.int().cpu().tolist()
        conf = boxes.conf.cpu().tolist()
        xyxy = boxes.xyxy.cpu().tolist()
        out = []
        for tid, ci, cf, bb in zip(ids, cls, conf, xyxy):
            name = self.names.get(int(ci), str(ci))
            out.append(Detection(
                track_id=int(tid), cls_id=int(ci), cls_name=name, conf=float(cf),
                bbox=(bb[0], bb[1], bb[2], bb[3]),
                centroid=((bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2),
            ))
        return out

    def run(
        self,
        source: str | Path,
        out_dir: str | Path,
        progress_cb: Callable[[dict], None] | None = None,
    ) -> dict:
        cfg = self.cfg
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        cap = cv2.VideoCapture(str(source))
        if not cap.isOpened():
            raise RuntimeError(f"无法打开视频: {source}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        if cfg.max_frames:
            total = min(total, cfg.max_frames) if total else cfg.max_frames

        line_pts = cfg.line or auto_line(w, h, cfg.line_ratio)
        line = VirtualLine((line_pts[0], line_pts[1]), (line_pts[2], line_pts[3]),
                           cfg.forward_label, cfg.backward_label)
        counter = VehicleCounter(
            line, fps=fps, allowed_classes=cfg.classes, dead_zone=cfg.dead_zone,
            stable_frames=cfg.stable_frames, cooldown_frames=cfg.cooldown_frames,
            line_margin=cfg.line_margin,
        )
        overlay = Overlay(line, counter)

        writer, video_path = None, None
        if cfg.save_video:
            for fourcc, ext in (("mp4v", ".mp4"), ("avc1", ".mp4"), ("MJPG", ".avi")):
                video_path = out / f"annotated{ext}"
                writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*fourcc), fps, (w, h))
                if writer.isOpened():
                    break
                writer.release()
            if not writer.isOpened():
                writer, video_path = None, None

        frames_for_gif: list[np.ndarray] = []
        event_frames: list[tuple[int, np.ndarray]] = []
        t0 = time.perf_counter()
        frame_idx = 0
        proc_frames = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok or (cfg.max_frames and frame_idx >= cfg.max_frames):
                    break
                results = self.model.track(
                    frame, persist=True, tracker=cfg.tracker, conf=cfg.conf, iou=cfg.iou,
                    imgsz=cfg.imgsz, device=cfg.device, classes=self.class_ids,
                    verbose=False,
                )
                dets = self._detections(results[0]) if results else []
                events = counter.update(dets, frame_idx)
                overlay.register(events, frame_idx)
                elapsed = time.perf_counter() - t0
                proc_fps = (frame_idx + 1) / elapsed if elapsed > 0 else 0
                annotated = overlay.draw(frame, dets, frame_idx, fps, proc_fps)
                if writer is not None:
                    writer.write(annotated)
                if frame_idx % 12 == 0 and len(frames_for_gif) < 24:
                    small = cv2.resize(annotated, (480, int(480 * h / w)))
                    frames_for_gif.append(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
                if events and len(event_frames) < 6:
                    event_frames.append((frame_idx, annotated.copy()))
                if progress_cb and (frame_idx % cfg.progress_every == 0 or total and frame_idx == total - 1):
                    progress_cb({"frame": frame_idx, "total": total, "count": counter.total,
                                 "proc_fps": round(proc_fps, 1)})
                frame_idx += 1
                proc_frames += 1
        finally:
            cap.release()
            if writer is not None:
                writer.release()
        elapsed = time.perf_counter() - t0

        # 演示素材
        for i, (fi, img) in enumerate(event_frames[:4]):
            cv2.imwrite(str(out / f"frame_event_{i + 1}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if frames_for_gif:
            try:
                from PIL import Image
                imgs = [Image.fromarray(a) for a in frames_for_gif]
                imgs[0].save(out / "preview.gif", save_all=True, append_images=imgs[1:],
                             duration=180, loop=0, optimize=True)
            except Exception:
                pass

        meta = {
            "source": str(source), "model": str(cfg.model), "tracker": cfg.tracker,
            "conf": cfg.conf, "imgsz": cfg.imgsz, "classes": list(cfg.classes),
            "line": list(line_pts), "frame_width": w, "frame_height": h,
            "source_fps": round(fps, 2), "frames": proc_frames,
            "elapsed_s": round(elapsed, 2), "processing_fps": round(proc_frames / elapsed, 2) if elapsed else 0,
            "device": cfg.device,
        }
        paths = {
            "csv": write_events_csv(counter, out / "events.csv"),
            "json": write_summary_json(counter, out / "summary.json", {"run": meta}),
            "md": write_markdown(counter, out / "result.md", meta),
            "video": video_path,
        }
        charts = write_charts(counter, out)
        (out / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        result = {"meta": meta, "summary": counter.summary(), "paths": {k: str(v) if v else None for k, v in paths.items()},
                  "charts": [str(p) for p in charts], "events": [e.as_dict() for e in counter.events]}
        if progress_cb:
            progress_cb({"frame": frame_idx, "total": total or frame_idx, "count": counter.total,
                         "proc_fps": result["meta"]["processing_fps"], "done": True})
        return result
