"""Flask Web 界面: 上传视频 -> 配置检测线 -> 后台计数 -> 在线查看标注视频与报表.

运行: python app/web.py   然后浏览器打开 http://127.0.0.1:5000
"""
from __future__ import annotations

import sys
import threading
import time
import uuid
from pathlib import Path

from flask import Flask, jsonify, redirect, render_template_string, request, send_file, url_for

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from src.pipeline import Config, VehicleCountingPipeline  # noqa: E402

RESULTS = BASE / "outputs" / "web"
RESULTS.mkdir(parents=True, exist_ok=True)
JOBS: dict = {}
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024

INDEX = """
<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<title>YOLO 车辆自动计数系统</title>
<style>
:root{--bg:#0f1420;--card:#1a2233;--line:#2b3850;--fg:#e8eef8;--accent:#4fc3f7;--ok:#66d9a0}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.6 -apple-system,"Segoe UI","Microsoft YaHei",sans-serif}
.wrap{max-width:900px;margin:0 auto;padding:32px 20px}
h1{font-size:26px;margin:0 0 6px} .sub{color:#93a4bf;margin-bottom:26px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:22px;margin-bottom:18px}
label{display:block;margin:12px 0 5px;color:#b6c5dc;font-size:13px}
input,select{width:100%;padding:9px 11px;background:#101827;color:var(--fg);border:1px solid var(--line);border-radius:7px}
.grid{display:grid;grid-template-columns:repeat(2,1fr);gap:14px}
button{margin-top:20px;padding:11px 26px;background:var(--accent);color:#071422;border:0;border-radius:8px;font-weight:700;cursor:pointer}
button:hover{filter:brightness(1.1)} .hint{font-size:12px;color:#8294b0;margin-top:8px}
a{color:var(--accent)} .tag{display:inline-block;background:#23364f;padding:2px 9px;border-radius:20px;font-size:12px;margin-right:6px}
</style></head><body><div class="wrap">
<h1>🚗 基于 Ultralytics YOLO 的车辆自动计数系统</h1>
<div class="sub">目标检测 + ByteTrack 多目标跟踪 + 虚拟检测线越线计数 · 车型/方向/时段流量分析</div>
<form class="card" action="/run" method="post" enctype="multipart/form-data">
  <label>视频文件 (mp4 / avi / mov)</label>
  <input type="file" name="video" accept="video/*">
  <div class="hint">不想上传? 勾选「使用内置示例视频」直接体验 12 辆车的合成车流。</div>
  <label style="margin-top:14px"><input type="checkbox" name="use_demo" value="1" style="width:auto"> 使用内置示例视频</label>
  <div class="grid">
    <div><label>检测线 x1,y1,x2,y2</label><input name="line" value="320,350,320,10"></div>
    <div><label>置信度阈值 conf</label><input name="conf" value="0.30"></div>
    <div><label>跟踪器</label><select name="tracker"><option value="bytetrack.yaml">ByteTrack</option><option value="botsort.yaml">BoT-SORT</option></select></div>
    <div><label>推理尺寸 imgsz</label><input name="imgsz" value="640"></div>
    <div><label>正向标签 (法向正侧)</label><input name="forward_label" value="IN"></div>
    <div><label>反向标签</label><input name="backward_label" value="OUT"></div>
  </div>
  <div class="hint">检测线方向决定正负侧: line=(320,350,320,10) 时法向指向右, 右行=IN, 左行=OUT。</div>
  <button type="submit">开始分析</button>
</form>
<div class="card"><span class="tag">CUDA/CPU 自动</span><span class="tag">逐帧跟踪</span><span class="tag">CSV/JSON 报表</span>
<p class="hint">命令行等价形式: <code>python cli.py --source demo/traffic_test.mp4 --line 320,350,320,10 --out outputs/demo</code></p></div>
</div></body></html>
"""

RESULT = """
<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><title>分析结果</title>
<style>
:root{--bg:#0f1420;--card:#1a2233;--line:#2b3850;--fg:#e8eef8;--accent:#4fc3f7}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.6 -apple-system,"Segoe UI","Microsoft YaHei",sans-serif}
.wrap{max-width:980px;margin:0 auto;padding:30px 20px}h1{font-size:24px;margin:0 0 18px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:20px;margin-bottom:18px}
.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}.kpi{background:#101827;border-radius:9px;padding:14px;text-align:center}
.kpi b{display:block;font-size:29px;color:var(--accent)}.kpi span{font-size:12px;color:#93a4bf}
table{border-collapse:collapse;width:100%;font-size:13px}th,td{padding:7px 9px;border-bottom:1px solid var(--line);text-align:left}
th{color:#93a4bf}video,img{max-width:100%;border-radius:8px}a{color:var(--accent)}
.bar{height:9px;background:#101827;border-radius:5px;overflow:hidden} .bar i{display:block;height:100%;background:var(--accent)}
</style></head><body><div class="wrap"><h1>分析结果 <a href="/" style="font-size:14px">← 返回</a></h1>
{% if not job.done %}
<div class="card" id="progress"><h3>正在处理…</h3><div class="bar"><i id="pbar" style="width:0%"></i></div>
<p id="ptext">准备中</p></div>
<script>
setInterval(()=>{fetch('/api/status/{{ jid }}').then(r=>r.json()).then(s=>{
 if(s.done){location.reload();return;}
 let pct=s.total?Math.round(100*s.frame/s.total):0;
 document.getElementById('pbar').style.width=pct+'%';
 document.getElementById('ptext').innerText=`帧 ${s.frame}/${s.total} · 已计数 ${s.count} 辆 · ${s.proc_fps} fps`;
})},1000)</script>
{% else %}
{% if job.error %}<div class="card" style="color:#ff8f8f">运行失败: {{ job.error }}</div>{% else %}
<div class="card"><div class="kpis">
  <div class="kpi"><b>{{ s.total_vehicles }}</b><span>累计计数</span></div>
  <div class="kpi"><b>{{ s.by_direction.get('forward',0) }}</b><span>{{ cfg.forward_label }} 正向</span></div>
  <div class="kpi"><b>{{ s.by_direction.get('backward',0) }}</b><span>{{ cfg.backward_label }} 反向</span></div>
  <div class="kpi"><b>{{ meta.processing_fps }}</b><span>处理 fps</span></div></div>
  <p style="font-size:13px;color:#93a4bf">车型分布: {{ s.by_class }} · 轨迹 ID 数 {{ s.unique_track_ids }} ·
  平均像素速度 {{ s.avg_speed_px_s }} px/s · 耗时 {{ meta.elapsed_s }}s</p>
  <a href="/download/{{ jid }}/events.csv">⬇ 逐车事件 CSV</a> ·
  <a href="/download/{{ jid }}/summary.json">⬇ 汇总 JSON</a> ·
  <a href="/download/{{ jid }}/result.md">⬇ Markdown 报告</a> ·
  <a href="/media/{{ jid }}/annotated.mp4">⬇ 标注视频</a>
</div>
{% if video %}<div class="card"><h3>标注视频 (含检测框、轨迹 ID、检测线与 HUD)</h3><video controls src="/media/{{ jid }}/{{ videoname }}"></video></div>{% endif %}
<div class="card"><h3>每 5 秒流量</h3><table><tr><th>时段(s)</th><th>正向</th><th>反向</th><th>合计</th></tr>
{% for b in s.timeline_5s %}<tr><td>{{ b.start_s }}~{{ b.end_s }}</td><td>{{ b.forward }}</td><td>{{ b.backward }}</td><td>{{ b.total }}</td></tr>{% endfor %}</table></div>
<div class="card"><h3>逐车越线事件</h3><table><tr><th>#</th><th>时间(s)</th><th>ID</th><th>车型</th><th>方向</th><th>置信度</th><th>交点</th></tr>
{% for e in events %}<tr><td>{{ loop.index }}</td><td>{{ e.timestamp_s }}</td><td>{{ e.track_id }}</td><td>{{ e.class }}</td>
<td>{{ e.direction_label }}</td><td>{{ e.confidence }}</td><td>({{ e.crossing_point[0] }}, {{ e.crossing_point[1] }})</td></tr>{% endfor %}</table></div>
{% for c in charts %}<div class="card"><img src="/media/{{ jid }}/{{ c }}"></div>{% endfor %}
{% endif %}{% endif %}</div></body></html>
"""


def _worker(jid: str, source: str, cfg: Config):
    job = JOBS[jid]
    try:
        pipe = VehicleCountingPipeline(cfg, BASE)
        result = pipe.run(source, RESULTS / jid, progress_cb=lambda s: job.update(s))
        job["result"] = result
    except Exception as e:  # noqa: BLE001
        job["error"] = str(e)
    finally:
        job["done"] = True


@app.route("/")
def index():
    return render_template_string(INDEX)


@app.route("/run", methods=["POST"])
def run():
    jid = uuid.uuid4().hex[:10]
    outdir = RESULTS / jid
    outdir.mkdir(parents=True, exist_ok=True)
    if request.form.get("use_demo"):
        source = str(BASE / "demo" / "traffic_test.mp4")
    else:
        f = request.files.get("video")
        if not f or not f.filename:
            return "请选择视频文件", 400
        source = str(outdir / "input.mp4")
        f.save(source)
    cfg = Config()
    cfg.conf = float(request.form.get("conf", 0.3))
    cfg.tracker = request.form.get("tracker", "bytetrack.yaml")
    cfg.imgsz = int(request.form.get("imgsz", 640))
    cfg.forward_label = request.form.get("forward_label", "IN") or "IN"
    cfg.backward_label = request.form.get("backward_label", "OUT") or "OUT"
    line = request.form.get("line", "")
    if line:
        try:
            cfg.line = tuple(float(v) for v in line.split(","))
        except ValueError:
            return "检测线格式应为 x1,y1,x2,y2", 400
    JOBS[jid] = {"done": False, "frame": 0, "total": 0, "count": 0, "proc_fps": 0,
                 "cfg": cfg, "created": time.time()}
    threading.Thread(target=_worker, args=(jid, source, cfg), daemon=True).start()
    return redirect(url_for("result_page", jid=jid))


@app.route("/api/status/<jid>")
def status(jid):
    j = JOBS.get(jid, {})
    return jsonify({k: v for k, v in j.items() if k not in ("result", "cfg")})


@app.route("/result/<jid>")
def result_page(jid):
    j = JOBS.get(jid)
    if not j:
        return "任务不存在", 404
    r = j.get("result")
    if not r:
        return render_template_string(RESULT, job=j, jid=jid)
    vp = r["paths"]["video"]
    videoname = Path(vp).name if vp else None
    return render_template_string(RESULT, job=j, jid=jid, s=r["summary"], meta=r["meta"],
                                   cfg=j["cfg"], events=r["events"], video=bool(videoname),
                                   videoname=videoname,
                                   charts=[Path(c).name for c in r["charts"]])


@app.route("/media/<jid>/<path:name>")
def media(jid, name):
    p = RESULTS / jid / name
    if not p.exists():
        return "not found", 404
    return send_file(p)


@app.route("/download/<jid>/<name>")
def download(jid, name):
    p = RESULTS / jid / name
    if not p.exists():
        return "not found", 404
    return send_file(p, as_attachment=True)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
