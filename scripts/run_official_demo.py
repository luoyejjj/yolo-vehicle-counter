"""复现 Ultralytics 官方 Quickstart (Predict / Track), 用于验证环境配置.

参考: https://docs.ultralytics.com/quickstart/  与  https://docs.ultralytics.com/modes/track/
运行: python scripts/run_official_demo.py
"""
from __future__ import annotations

from pathlib import Path

import cv2
from ultralytics import YOLO

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "outputs" / "baseline"
OUT.mkdir(parents=True, exist_ok=True)


def main():
    print(">>> 1. 加载官方预训练权重 yolo11n.pt")
    model = YOLO(str(BASE / "weights" / "yolo11n.pt"))
    print("    类别数:", len(model.names), "| 车辆类:",
          {k: v for k, v in model.names.items() if v in ("car", "bus", "truck", "motorcycle")})

    print(">>> 2. 官方 Predict 示例 (bus.jpg)")
    results = model(str(BASE / "assets" / "bus.jpg"), conf=0.25, verbose=False)
    r = results[0]
    print("    检测到", len(r.boxes), "个目标:")
    for b in r.boxes:
        print(f"      {model.names[int(b.cls)]:<12s} conf={float(b.conf):.3f} box={[round(v) for v in b.xyxy[0].tolist()]}")
    r.save(str(OUT / "official_predict.jpg"))
    print("    标注图 ->", OUT / "official_predict.jpg")

    print(">>> 3. 官方 CLI 等价形式")
    print("    yolo predict model=weights/yolo11n.pt source=assets/bus.jpg conf=0.25")

    print(">>> 4. 官方 Track 示例 (逐帧 persist=True)")
    # 官方 track 文档中的 OpenCV 循环形式, 这里用测试视频; 若无视频则用静态图重复帧
    video = BASE / "demo" / "traffic_test.mp4"
    if video.exists():
        cap = cv2.VideoCapture(str(video))
        ids_per_frame = []
        n = 0
        while cap.isOpened() and n < 30:
            ok, frame = cap.read()
            if not ok:
                break
            res = model.track(frame, persist=True, tracker="bytetrack.yaml", verbose=False)[0]
            ids = res.boxes.id
            ids_per_frame.append(ids.int().tolist() if ids is not None else [])
            n += 1
        cap.release()
        print(f"    前 {n} 帧 track ID: {ids_per_frame[:5]} ...")
    else:
        print("    未找到 demo/traffic_test.mp4, 跳过 (可先运行 scripts/make_test_video.py)")
    print(">>> 基线运行完成")


if __name__ == "__main__":
    main()
