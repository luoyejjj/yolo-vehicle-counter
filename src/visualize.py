"""结果可视化: 自建 HUD 叠加层 (不调用 ultralytics 的 result.plot())."""
from __future__ import annotations

import cv2
import numpy as np

from .counter import CrossingEvent, Detection, VehicleCounter, VirtualLine

PALETTE = {
    "car": (60, 190, 255),
    "bus": (255, 140, 60),
    "truck": (120, 90, 255),
    "motorcycle": (80, 220, 120),
    "bicycle": (200, 200, 80),
    "train": (180, 120, 255),
}
DEFAULT_COLOR = (200, 220, 240)
FONT = cv2.FONT_HERSHEY_SIMPLEX


class Overlay:
    def __init__(self, line: VirtualLine, counter: VehicleCounter, flash_frames: int = 18):
        self.line = line
        self.counter = counter
        self.flash_frames = flash_frames
        self.flashes: list[tuple[CrossingEvent, int]] = []

    def register(self, events: list[CrossingEvent], frame_idx: int):
        self.flashes.extend((e, frame_idx) for e in events)
        self.flashes = [(e, f) for e, f in self.flashes if frame_idx - f <= self.flash_frames]

    def _draw_line(self, img):
        p1 = tuple(int(v) for v in self.line.p1)
        p2 = tuple(int(v) for v in self.line.p2)
        cv2.line(img, p1, p2, (40, 40, 40), 6, cv2.LINE_AA)
        cv2.line(img, p1, p2, (80, 255, 120), 2, cv2.LINE_AA)
        mid = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)
        nx, ny = self.line.normal
        for sign in (1, -1):
            end = (int(mid[0] + sign * nx * 34), int(mid[1] + sign * ny * 34))
            cv2.arrowedLine(img, mid, end, (80, 255, 120), 2, cv2.LINE_AA, tipLength=0.4)
        cv2.putText(img, "COUNT LINE", (p1[0] + 6, p1[1] - 10), FONT, 0.5, (80, 255, 120), 1, cv2.LINE_AA)
        cv2.putText(img, f"{self.line.forward_label} (+)", (p2[0] - 130, p2[1] + 20), FONT, 0.45,
                    (160, 255, 180), 1, cv2.LINE_AA)
        cv2.putText(img, f"{self.line.backward_label} (-)", (p1[0] + 6, p1[1] + 20), FONT, 0.45,
                    (160, 255, 180), 1, cv2.LINE_AA)

    def _draw_boxes(self, img, detections: list[Detection]):
        for d in detections:
            color = PALETTE.get(d.cls_name, DEFAULT_COLOR)
            x1, y1, x2, y2 = (int(v) for v in d.bbox)
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
            label = f"#{d.track_id} {d.cls_name} {d.conf:.2f}"
            (tw, th), _ = cv2.getTextSize(label, FONT, 0.45, 1)
            cv2.rectangle(img, (x1, max(0, y1 - th - 8)), (x1 + tw + 6, y1), color, -1)
            cv2.putText(img, label, (x1 + 3, max(12, y1 - 5)), FONT, 0.45, (20, 20, 20), 1, cv2.LINE_AA)
            cv2.circle(img, (int(d.centroid[0]), int(d.centroid[1])), 3, color, -1)

    def _draw_hud(self, img, frame_idx: int, fps: float, proc_fps: float):
        h, w = img.shape[:2]
        panel_w = 250
        by_dir = self.counter.by_direction()
        by_cls = self.counter.by_class()
        lines = [
            "YOLO VEHICLE COUNTER",
            f"Frame {frame_idx:5d}   t={frame_idx / max(fps, 1):6.2f}s",
            f"TOTAL  {self.counter.total:4d}   (tracks {len(self.counter.total_unique_ids)})",
            f"  {self.line.forward_label}: {by_dir['forward']:3d}   {self.line.backward_label}: {by_dir['backward']:3d}",
        ]
        for name in ("car", "bus", "truck", "motorcycle"):
            if by_cls.get(name):
                lines.append(f"  {name:<12s} {by_cls[name]:3d}")
        # 面板高度自适应
        ph = 18 + 20 * len(lines) + 6
        overlay = img.copy()
        cv2.rectangle(overlay, (0, 0), (panel_w, ph), (18, 20, 26), -1)
        cv2.addWeighted(overlay, 0.72, img, 0.28, 0, img)
        for i, text in enumerate(lines):
            color = (255, 255, 255) if i else (100, 230, 255)
            cv2.putText(img, text, (10, 22 + 20 * i), FONT, 0.48, color, 1, cv2.LINE_AA)
        cv2.putText(img, f"src {fps:.1f}fps | proc {proc_fps:.1f}fps", (10, h - 12), FONT, 0.45,
                    (180, 190, 200), 1, cv2.LINE_AA)

    def _draw_flashes(self, img, frame_idx: int):
        for ev, f0 in self.flashes:
            age = frame_idx - f0
            alpha = max(0.0, 1 - age / self.flash_frames)
            cx, cy = (int(v) for v in ev.crossing_point)
            color = (60, 200, 255) if ev.direction == "forward" else (255, 120, 200)
            cv2.circle(img, (cx, cy), int(8 + 14 * (1 - alpha)), color, 2, cv2.LINE_AA)
            txt = f"+1 {ev.cls_name} {ev.direction_label}"
            cv2.putText(img, txt, (cx + 12, cy - 12 + int(10 * (1 - alpha))), FONT, 0.55,
                        color, 2, cv2.LINE_AA)

    def draw(self, img, detections, frame_idx, fps, proc_fps) -> np.ndarray:
        out = img.copy()
        self._draw_boxes(out, detections)
        self._draw_line(out)
        self._draw_flashes(out, frame_idx)
        self._draw_hud(out, frame_idx, fps, proc_fps)
        return out
