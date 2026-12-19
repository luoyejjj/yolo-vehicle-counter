"""计数核心逻辑的纯 Python 单元测试 (不需要模型/权重/显卡).

运行: python -m unittest discover -s tests -v
"""
import unittest

from src.counter import Detection, VehicleCounter, VirtualLine


def det(tid, x, y, cls="car", cid=2, conf=0.9):
    return Detection(tid, cid, cls, conf, (x - 10, y - 6, x + 10, y + 6), (x, y))


class TestVirtualLine(unittest.TestCase):
    def setUp(self):
        self.line = VirtualLine((0, 50), (100, 50), "IN", "OUT")

    def test_side_and_deadzone(self):
        self.assertEqual(self.line.side((30, 60), 4), 1)
        self.assertEqual(self.line.side((30, 40), 4), -1)
        self.assertEqual(self.line.side((30, 52), 4), 0)

    def test_crossing_param(self):
        t, s = self.line.crossing_param((30, 40), (30, 60))
        self.assertAlmostEqual(t, 0.5)
        self.assertAlmostEqual(s, 30)
        self.assertTrue(self.line.in_segment(s))
        self.assertFalse(self.line.in_segment(200))


class TestVehicleCounter(unittest.TestCase):
    def make(self, **kw):
        line = VirtualLine((0, 50), (100, 50), "IN", "OUT")
        args = dict(fps=10, allowed_classes={"car", "bus"}, dead_zone=4, stable_frames=2,
                    cooldown_frames=10, min_track_frames=1, line_margin=0)
        args.update(kw)
        return VehicleCounter(line, **args)

    def feed(self, counter, tid, ys, cls="car", start=0):
        evs = []
        for i, y in enumerate(ys):
            evs += counter.update([det(tid, 30, y, cls)], start + i)
        return evs

    def test_single_forward_crossing(self):
        c = self.make()
        evs = self.feed(c, 7, [20, 25, 30, 35, 40, 45, 52, 56, 60, 65])
        self.assertEqual(len(evs), 1)
        self.assertEqual(evs[0].direction, "forward")
        self.assertEqual(evs[0].direction_label, "IN")
        self.assertEqual(c.total, 1)
        self.assertAlmostEqual(evs[0].crossing_point[1], 50, delta=2)

    def test_bidirectional(self):
        c = self.make(cooldown_frames=0)
        ys = [20, 30, 40, 55, 65, 55, 45, 35, 25]
        evs = self.feed(c, 1, ys)
        self.assertEqual([e.direction for e in evs], ["forward", "backward"])
        self.assertEqual(c.by_direction()["forward"], 1)
        self.assertEqual(c.by_direction()["backward"], 1)

    def test_jitter_around_line_does_not_double_count(self):
        c = self.make(cooldown_frames=0)
        ys = [20, 40, 48, 51, 49, 52, 47, 53, 48, 52, 60]
        evs = self.feed(c, 3, ys)
        self.assertLessEqual(len(evs), 1, "死区+连续帧确认应抑制抖动重复计数")

    def test_out_of_segment_not_counted(self):
        c = self.make(line_margin=0)
        evs = self.feed(c, 4, [20, 30, 40, 55, 65])  # x=30 在线段范围内
        self.assertEqual(len(evs), 1)
        c2 = self.make(line_margin=0)
        evs2 = []
        for i, y in enumerate([20, 30, 40, 55, 65]):
            evs2 += c2.update([det(4, 300, y)], i)  # x=300 远在线段外
        self.assertEqual(evs2, [])

    def test_class_filter(self):
        c = self.make()
        evs = self.feed(c, 5, [20, 30, 40, 55, 65], cls="person")
        self.assertEqual(evs, [])
        self.assertEqual(c.total, 0)

    def test_cooldown(self):
        c = self.make(cooldown_frames=100)
        ys = [20, 30, 40, 55, 60, 50, 40, 30, 25, 35, 45, 55, 60]
        evs = self.feed(c, 6, ys)
        # 冷却按方向隔离: 每个方向最多计一次
        self.assertEqual(len([e for e in evs if e.direction == "forward"]), 1)
        self.assertEqual(len([e for e in evs if e.direction == "backward"]), 1)

    def test_summary_and_timeline(self):
        c = self.make(cooldown_frames=0)
        self.feed(c, 8, [20, 30, 40, 55, 60], cls="bus")
        s = c.summary()
        self.assertEqual(s["total_vehicles"], 1)
        self.assertEqual(s["by_class"]["bus"], 1)
        self.assertEqual(s["unique_track_ids"], 1)
        self.assertTrue(s["timeline_5s"])
        self.assertIsNotNone(s["avg_speed_px_s"])


if __name__ == "__main__":
    unittest.main()
