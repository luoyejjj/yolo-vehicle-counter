"""生成带精确真值的合成车流测试视频 (可复现的评测集).

车辆精灵图来自真实照片, 由 YOLO 检测框裁剪得到 (assets/sprites/*.png),
背景为程序化绘制的路面. 因此既能被真实检测器检出, 又知道每辆车的
出现/消失帧、车型、方向与越线时刻, 可定量评测计数准确率.

运行: python scripts/make_test_video.py
输出: demo/traffic_test.mp4, demo/ground_truth.json
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

BASE = Path(__file__).resolve().parents[1]
W, H, FPS, N_FRAMES = 640, 360, 20, 320  # 16 秒
LINE_X = 320

# (精灵, 车型, 起始帧, 速度px/帧, 车道y, 运动方向)  方向: +1 右行(IN), -1 左行(OUT)
SCHEDULE = [
    ("1007410.png", "car",   0,  7.0, 105,  1),
    ("170811.png",  "car",  18,  6.0, 250, -1),
    ("bus.png",     "bus",  30,  5.5, 105,  1),
    ("2365572.png", "car",  52,  8.0, 250, -1),
    ("116675.png",  "car",  62,  6.5, 105,  1),
    ("3802510.png", "car",  90,  7.5, 250, -1),
    ("1007410.png", "car", 104,  6.0, 105,  1),
    ("bus.png",     "bus", 120,  5.0, 250, -1),
    ("170811.png",  "car", 140,  8.5, 105,  1),
    ("116675.png",  "car", 160,  7.0, 250, -1),
    ("2365572.png", "car", 180,  6.5, 105,  1),
    ("3802510.png", "car", 200,  8.0, 250, -1),
]

SPRITE_H = {"car": 78, "bus": 96, "truck": 92}


def make_background() -> np.ndarray:
    rng = np.random.default_rng(7)
    img = np.zeros((H, W, 3), dtype=np.uint8)
    for y in range(H):
        img[y, :, :] = (72 + int(14 * y / H), 76 + int(14 * y / H), 80 + int(14 * y / H))
    noise = rng.normal(0, 4, (H, W, 1)).astype(np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    # 两条车道分隔虚线 (垂直于运动方向 -> 竖直虚线不合适, 这里画水平虚线分隔上下车道)
    for x in range(0, W, 60):
        cv2.line(img, (x, H // 2), (min(x + 30, W), H // 2), (200, 205, 210), 2)
    cv2.line(img, (0, 20), (W, 20), (190, 195, 200), 2)
    cv2.line(img, (0, H - 20), (W, H - 20), (190, 195, 200), 2)
    return img


def load_sprite(name: str, cls_name: str, flip: bool) -> np.ndarray:
    p = BASE / "assets" / "sprites" / name
    img = cv2.imread(str(p))
    if img is None:
        raise FileNotFoundError(p)
    hh = SPRITE_H[cls_name]
    ww = int(img.shape[1] * hh / img.shape[0])
    img = cv2.resize(img, (ww, hh), interpolation=cv2.INTER_AREA)
    if flip:
        img = cv2.flip(img, 1)
    return img


def feather(alpha: np.ndarray) -> np.ndarray:
    """矩形边缘羽化, 减轻拼贴痕迹."""
    h, w = alpha.shape
    kx = np.ones((1, w), np.float32)
    edge = max(3, int(min(h, w) * 0.04))
    ramp = np.linspace(0, 1, edge, dtype=np.float32)
    kx[0, :edge] = ramp
    kx[0, -edge:] = ramp[::-1]
    ky = np.ones((h, 1), np.float32)
    ky[:edge, 0] = ramp
    ky[-edge:, 0] = ramp[::-1]
    return kx * ky


def main():
    out = BASE / "demo"
    out.mkdir(exist_ok=True)
    bg = make_background()
    vehicles = []
    for i, (sprite, cls_name, start, speed, lane_y, direction) in enumerate(SCHEDULE):
        im = load_sprite(sprite, cls_name, direction < 0)
        w, h = im.shape[1], im.shape[0]
        x0 = -w if direction > 0 else W + w
        vehicles.append(dict(id=i + 1, cls=cls_name, sprite=sprite, start=start, speed=speed,
                              y=lane_y, direction=direction, x0=x0, w=w, h=h, img=im))
        # 真值越线帧: 质心 x 到达 LINE_X
        cross_frame = start + abs(LINE_X - x0) / speed
        vehicles[-1]["gt_cross_frame"] = round(cross_frame, 2)
        vehicles[-1]["gt_direction"] = "forward" if direction > 0 else "backward"
        vehicles[-1]["crosses_in_video"] = cross_frame < N_FRAMES - 2

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    video = out / "traffic_test.mp4"
    vw = cv2.VideoWriter(str(video), fourcc, FPS, (W, H))
    if not vw.isOpened():
        raise RuntimeError("无法创建视频写入器")
    alpha_cache = {}
    for f in range(N_FRAMES):
        frame = bg.copy()
        for v in vehicles:
            t = f - v["start"]
            if t < 0:
                continue
            cx = v["x0"] + v["direction"] * v["speed"] * t
            if cx < -v["w"] or cx > W + v["w"]:
                continue
            x = int(cx - v["w"] / 2)
            y = int(v["y"] - v["h"] / 2)
            x1, y1 = max(0, x), max(0, y)
            x2, y2 = min(W, x + v["w"]), min(H, y + v["h"])
            if x2 <= x1 or y2 <= y1:
                continue
            patch = v["img"][y1 - y:y2 - y, x1 - x:x2 - x]
            key = (v["sprite"], v["cls"], v["direction"])
            if key not in alpha_cache:
                alpha_cache[key] = feather(np.ones(v["img"].shape[:2], np.float32))
            a = alpha_cache[key][y1 - y:y2 - y, x1 - x:x2 - x][..., None]
            roi = frame[y1:y2, x1:x2].astype(np.float32)
            frame[y1:y2, x1:x2] = (patch.astype(np.float32) * a + roi * (1 - a)).astype(np.uint8)
        vw.write(frame)
    vw.release()

    gt = {
        "video": str(video.relative_to(BASE)).replace("\\", "/"),
        "width": W, "height": H, "fps": FPS, "frames": N_FRAMES,
        "counting_line": [LINE_X, H - 10, LINE_X, 10],
        "expected_total": sum(v["crosses_in_video"] for v in vehicles),
        "expected_by_direction": {"forward": sum(v["direction"] > 0 and v["crosses_in_video"] for v in vehicles),
                                  "backward": sum(v["direction"] < 0 and v["crosses_in_video"] for v in vehicles)},
        "expected_by_class": {c: sum(v["cls"] == c and v["crosses_in_video"] for v in vehicles)
                             for c in ("car", "bus")},
        "vehicles": [{k: v for k, v in veh.items() if k != "img"} for veh in vehicles],
    }
    (out / "ground_truth.json").write_text(json.dumps(gt, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"生成 {video} ({W}x{H}, {FPS}fps, {N_FRAMES}帧)")
    print("真值:", gt["expected_total"], gt["expected_by_direction"], gt["expected_by_class"])
    print("真值文件 ->", out / "ground_truth.json")


if __name__ == "__main__":
    main()
