"""虚拟检测线越线计数核心逻辑.

本模块不依赖 ultralytics / torch / cv2, 因此可以脱离模型做纯逻辑单元测试.
设计要点:
  1. 用 track ID 的质心轨迹相对检测线的"有符号距离"判定越线;
  2. 死区 + 连续帧确认 (hysteresis) 抑制质心抖动造成的重复计数;
  3. 同一 ID 同一方向的冷却帧, 抑制 ID 闪烁/短暂遮挡导致的重复计数;
  4. 计算质心与检测线的交点, 只有当交点落在线段范围内才计数 (支持任意倾斜的线);
  5. 方向判别 (正向 / 反向) 与车型分类统计.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from typing import Iterable, Sequence

Point = tuple[float, float]


@dataclass(frozen=True)
class Detection:
    """一帧中一个被跟踪的目标."""

    track_id: int
    cls_id: int
    cls_name: str
    conf: float
    bbox: tuple[float, float, float, float]  # xyxy
    centroid: Point


@dataclass
class CrossingEvent:
    """一次确认的越线事件."""

    track_id: int
    frame: int
    timestamp: float
    direction: str          # forward / backward
    direction_label: str   # 用户可读标签, 如 "进城" / "出城"
    cls_name: str
    conf: float
    centroid: Point
    crossing_point: Point
    speed_px_s: float | None

    def as_dict(self) -> dict:
        return {
            "track_id": self.track_id,
            "frame": self.frame,
            "timestamp_s": round(self.timestamp, 3),
            "direction": self.direction,
            "direction_label": self.direction_label,
            "class": self.cls_name,
            "confidence": round(self.conf, 3),
            "centroid": [round(v, 1) for v in self.centroid],
            "crossing_point": [round(v, 1) for v in self.crossing_point],
            "speed_px_s": None if self.speed_px_s is None else round(self.speed_px_s, 1),
        }


class VirtualLine:
    """有向线段检测线. 法向量 normal = (-ty, tx), 正侧为 forward 方向."""

    def __init__(self, p1: Point, p2: Point, forward_label: str = "正向", backward_label: str = "反向"):
        self.p1 = (float(p1[0]), float(p1[1]))
        self.p2 = (float(p2[0]), float(p2[1]))
        dx, dy = self.p2[0] - self.p1[0], self.p2[1] - self.p1[1]
        self.length = math.hypot(dx, dy)
        if self.length < 1e-6:
            raise ValueError("检测线长度不能为 0")
        self.tangent = (dx / self.length, dy / self.length)
        self.normal = (-self.tangent[1], self.tangent[0])
        self.forward_label = forward_label
        self.backward_label = backward_label

    def signed_distance(self, p: Point) -> float:
        return (p[0] - self.p1[0]) * self.normal[0] + (p[1] - self.p1[1]) * self.normal[1]

    def side(self, p: Point, dead_zone: float = 0.0) -> int:
        d = self.signed_distance(p)
        if d > dead_zone:
            return 1
        if d < -dead_zone:
            return -1
        return 0

    def crossing_param(self, p_prev: Point, p_cur: Point) -> tuple[float, float] | None:
        """返回 (t, s): t 为质心移动线段上的交点参数, s 为交点在检测线上的投影长度."""
        d0, d1 = self.signed_distance(p_prev), self.signed_distance(p_cur)
        if d0 * d1 > 0 or abs(d1 - d0) < 1e-9:
            return None
        t = d0 / (d0 - d1)
        t = min(1.0, max(0.0, t))
        cx = p_prev[0] + t * (p_cur[0] - p_prev[0])
        cy = p_prev[1] + t * (p_cur[1] - p_prev[1])
        s = (cx - self.p1[0]) * self.tangent[0] + (cy - self.p1[1]) * self.tangent[1]
        return t, s

    def in_segment(self, s: float, margin: float = 0.0) -> bool:
        return -margin <= s <= self.length + margin

    def label_of(self, direction: str) -> str:
        return self.forward_label if direction == "forward" else self.backward_label


@dataclass
class _TrackState:
    track_id: int
    cls_name: str
    max_conf: float
    first_frame: int
    last_frame: int
    side: int = 0
    anchor: Point | None = None       # 最近一个"已确认侧"的质心, 用于求越线交点
    pending_side: int = 0
    pending_count: int = 0
    history: deque = field(default_factory=lambda: deque(maxlen=30))
    last_count_frame: dict = field(default_factory=lambda: {"forward": -10**9, "backward": -10**9})


class VehicleCounter:
    """基于轨迹 ID 的越线计数器."""

    def __init__(
        self,
        line: VirtualLine,
        fps: float = 30.0,
        allowed_classes: Iterable[str] | None = None,
        dead_zone: float = 4.0,
        stable_frames: int = 2,
        cooldown_frames: int = 15,
        min_track_frames: int = 2,
        line_margin: float = 0.0,
        max_track_gap: int = 60,
    ):
        self.line = line
        self.fps = float(fps) if fps and fps > 0 else 30.0
        self.allowed = set(allowed_classes) if allowed_classes else None
        self.dead_zone = float(dead_zone)
        self.stable_frames = max(1, int(stable_frames))
        self.cooldown_frames = int(cooldown_frames)
        self.min_track_frames = int(min_track_frames)
        self.line_margin = float(line_margin)
        self.max_track_gap = int(max_track_gap)
        self.states: dict[int, _TrackState] = {}
        self.events: list[CrossingEvent] = []
        self.total_unique_ids: set[int] = set()

    def _speed(self, state: _TrackState) -> float | None:
        hist = list(state.history)
        if len(hist) < 2:
            return None
        use = [h for h in hist if h[0] >= hist[-1][0] - 10]
        if len(use) < 2:
            use = hist[-2:]
        f0, p0 = use[0]
        f1, p1 = use[-1]
        dt = (f1 - f0) / self.fps
        if dt <= 0:
            return None
        return math.hypot(p1[0] - p0[0], p1[1] - p0[1]) / dt

    def update(self, detections: Sequence[Detection], frame_idx: int) -> list[CrossingEvent]:
        """喂入一帧的跟踪结果, 返回本帧新产生的越线事件."""
        seen = set()
        new_events: list[CrossingEvent] = []
        for det in detections:
            if det.track_id is None:
                continue
            if self.allowed is not None and det.cls_name not in self.allowed:
                continue
            tid = int(det.track_id)
            seen.add(tid)
            self.total_unique_ids.add(tid)
            st = self.states.get(tid)
            if st is None:
                st = _TrackState(tid, det.cls_name, det.conf, frame_idx, frame_idx)
                self.states[tid] = st
            st.last_frame = frame_idx
            st.cls_name = det.cls_name
            st.max_conf = max(st.max_conf, det.conf)
            st.history.append((frame_idx, det.centroid))
            side = self.line.side(det.centroid, self.dead_zone)
            if side == 0:
                st.pending_side, st.pending_count = 0, 0
                continue
            if side == st.side:
                st.anchor = det.centroid      # 刷新已确认侧的锚点
                st.pending_side, st.pending_count = 0, 0
                continue
            if side == st.pending_side:
                st.pending_count += 1
            else:
                st.pending_side, st.pending_count = side, 1
            if st.pending_count < self.stable_frames:
                continue

            if st.side == 0:
                st.side = side  # 首次出现只建立初始侧, 不计数
                st.anchor = det.centroid
                continue

            direction = "forward" if side > st.side else "backward"
            anchor = st.anchor if st.anchor is not None else det.centroid
            cross = self.line.crossing_param(anchor, det.centroid)
            ok = cross is not None and self.line.in_segment(cross[1], self.line_margin)
            cooled = frame_idx - st.last_count_frame[direction] > self.cooldown_frames
            mature = frame_idx - st.first_frame >= self.min_track_frames
            if ok and cooled and mature:
                f0, f1 = anchor, det.centroid
                t = cross[0]
                cp = (f0[0] + t * (f1[0] - f0[0]), f0[1] + t * (f1[1] - f0[1]))
                ev = CrossingEvent(
                    track_id=tid,
                    frame=frame_idx,
                    timestamp=frame_idx / self.fps,
                    direction=direction,
                    direction_label=self.line.label_of(direction),
                    cls_name=det.cls_name,
                    conf=det.conf,
                    centroid=det.centroid,
                    crossing_point=cp,
                    speed_px_s=self._speed(st),
                )
                new_events.append(ev)
                self.events.append(ev)
                st.last_count_frame[direction] = frame_idx
            st.side = side
            st.anchor = det.centroid
            st.pending_side, st.pending_count = 0, 0

        # 清理长时间消失的轨迹, 避免内存增长
        if frame_idx % 30 == 0:
            for tid in [k for k, v in self.states.items() if frame_idx - v.last_frame > self.max_track_gap]:
                del self.states[tid]
        return new_events

    # ---------------- 统计 ----------------
    @property
    def total(self) -> int:
        return len(self.events)

    def by_direction(self) -> Counter:
        return Counter(e.direction for e in self.events)

    def by_class(self) -> Counter:
        return Counter(e.cls_name for e in self.events)

    def by_class_direction(self) -> dict:
        out: dict[str, Counter] = defaultdict(Counter)
        for e in self.events:
            out[e.cls_name][e.direction] += 1
        return {k: dict(v) for k, v in out.items()}

    def timeline(self, bin_seconds: float = 5.0) -> list[dict]:
        if not self.events:
            return []
        bins: dict[int, Counter] = defaultdict(Counter)
        for e in self.events:
            k = int(e.timestamp // bin_seconds)
            bins[k][e.direction] += 1
        return [
            {
                "bin": k,
                "start_s": round(k * bin_seconds, 2),
                "end_s": round((k + 1) * bin_seconds, 2),
                "forward": bins[k]["forward"],
                "backward": bins[k]["backward"],
                "total": bins[k]["forward"] + bins[k]["backward"],
            }
            for k in sorted(bins)
        ]

    def summary(self) -> dict:
        speeds = [e.speed_px_s for e in self.events if e.speed_px_s is not None]
        tl = self.timeline()
        peak = max(tl, key=lambda x: x["total"]) if tl else None
        return {
            "total_vehicles": self.total,
            "by_direction": dict(self.by_direction()),
            "by_class": dict(self.by_class()),
            "by_class_direction": self.by_class_direction(),
            "unique_track_ids": len(self.total_unique_ids),
            "avg_speed_px_s": round(sum(speeds) / len(speeds), 2) if speeds else None,
            "timeline_5s": tl,
            "peak_bin": peak,
            "first_event_s": round(self.events[0].timestamp, 2) if self.events else None,
            "last_event_s": round(self.events[-1].timestamp, 2) if self.events else None,
        }
