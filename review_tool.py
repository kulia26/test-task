#!/usr/bin/env python3
"""
Локальний інтерактивний веб-інспектор для ручної перевірки та правки
найбільш неоднозначних кадрів після автомаркування двома моделями (Grounding DINO + OWLv2).

Запуск:
    .venv/bin/python review_tool.py
Після запуску відкрийте у браузері: http://127.0.0.1:8765
"""

import argparse
import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

ROOT_DIR = Path(__file__).resolve().parent
META_PATH = ROOT_DIR / "dataset" / "consensus_metadata.json"

HTML_PAGE = """<!DOCTYPE html>
<html lang="uk">
<head>
<meta charset="UTF-8" />
<title>Review Tool — 2 Точки Правди (Grounding DINO + OWLv2)</title>
<style>
  * { box-sizing: border-box; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
  body { margin: 0; background: #11161d; color: #e6edf3; display: flex; height: 100vh; overflow: hidden; }
  #sidebar { width: 340px; background: #161b22; border-right: 1px solid #30363d; display: flex; flex-direction: column; }
  #sidebar-header { padding: 14px; border-bottom: 1px solid #30363d; }
  #sidebar-header h2 { margin: 0 0 8px 0; font-size: 15px; color: #58a6ff; }
  #filter-select { width: 100%; padding: 7px; background: #0d1117; color: #e6edf3; border: 1px solid #30363d; border-radius: 6px; }
  #frame-list { flex: 1; overflow-y: auto; padding: 6px; }
  .frame-item { padding: 8px 10px; margin-bottom: 4px; border-radius: 6px; cursor: pointer; font-size: 12.5px; border: 1px solid transparent; }
  .frame-item:hover { background: #1f2630; }
  .frame-item.active { background: #1f3247; border-color: #58a6ff; }
  .frame-item .meta { color: #8b949e; font-size: 11px; margin-top: 3px; display: flex; justify-content: space-between; }
  .badge-rev { color: #3fb950; font-weight: 600; }
  .badge-unc { color: #f0883e; font-weight: 600; }
  #main { flex: 1; display: flex; flex-direction: column; overflow: hidden; }
  #toolbar { padding: 10px 16px; background: #161b22; border-bottom: 1px solid #30363d; display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
  button { padding: 7px 13px; border-radius: 6px; border: 1px solid #30363d; background: #21262d; color: #e6edf3; cursor: pointer; font-size: 13px; }
  button:hover { background: #30363d; }
  button.primary { background: #238636; border-color: #2ea043; font-weight: 600; }
  button.primary:hover { background: #2ea043; }
  .legend { display: flex; gap: 14px; font-size: 12px; margin-left: auto; color: #c9d1d9; }
  .dot { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 5px; vertical-align: middle; }
  #canvas-wrap { flex: 1; display: flex; align-items: center; justify-content: center; overflow: auto; padding: 12px; position: relative; }
  canvas { max-width: 100%; max-height: 100%; box-shadow: 0 4px 24px rgba(0,0,0,0.5); cursor: crosshair; }
  #statusbar { padding: 8px 16px; background: #161b22; border-top: 1px solid #30363d; font-size: 12px; color: #8b949e; display: flex; justify-content: space-between; }
</style>
</head>
<body>
  <div id="sidebar">
    <div id="sidebar-header">
      <h2>Черга ручної перевірки (за невпевненістю)</h2>
      <select id="filter-select">
        <option value="new_eval">Нове відео: eval_town_drone_4686108</option>
        <option value="all">Усі кадри (спадання Uncertainty)</option>
        <option value="unreviewed">Тільки неперевірені</option>
        <option value="train">Тільки Train</option>
        <option value="eval">Тільки Eval (усі)</option>
      </select>
    </div>
    <div id="frame-list"></div>
  </div>
  <div id="main">
    <div id="toolbar">
      <button onclick="prevFrame()">← Попередній (A)</button>
      <button onclick="nextFrame()">Наступний (D) →</button>
      <button class="primary" onclick="saveCurrent(true)">Зберегти і далі (S / Space)</button>
      <button onclick="undoAction()">Скасувати дію (Z)</button>
      <div class="legend">
        <span><i class="dot" style="background:#00ff44"></i>Consensus (клік = видалити)</span>
        <span><i class="dot" style="background:#ffd700"></i>1 модель / сумнівний (клік = видалити)</span>
        <span><i class="dot" style="border:2px dashed #ff4444"></i>Кандидат (клік = прийняти)</span>
        <span>Затиснути мишу = новий бокс</span>
      </div>
    </div>
    <div id="canvas-wrap">
      <canvas id="cv"></canvas>
    </div>
    <div id="statusbar">
      <span id="info-text">Завантаження...</span>
      <span id="hover-text">Наведіть на бокс, щоб побачити скори Grounding DINO та OWLv2</span>
    </div>
  </div>

<script>
let allFrames = [];
let filteredIdx = [];
let curPos = 0;
let imgObj = new Image();
let undoStack = [];
let isDragging = false;
let dragStart = null;
let dragCur = null;

const cv = document.getElementById("cv");
const ctx = cv.getContext("2d");

async function init() {
  const res = await fetch("/api/frames");
  const data = await res.json();
  allFrames = data.frames;
  allFrames.sort((a, b) => b.uncertainty_score - a.uncertainty_score);
  applyFilter();
}

document.getElementById("filter-select").addEventListener("change", applyFilter);

function applyFilter() {
  const mode = document.getElementById("filter-select").value;
  filteredIdx = [];
  allFrames.forEach((f, idx) => {
    if (mode === "new_eval" && f.video !== "eval_town_drone_4686108") return;
    if (mode === "unreviewed" && f.reviewed) return;
    if (mode === "train" && f.split !== "train") return;
    if (mode === "eval" && f.split !== "eval") return;
    filteredIdx.push(idx);
  });
  curPos = 0;
  renderSidebar();
  if (filteredIdx.length > 0) loadFrame(0);
}

function renderSidebar() {
  const list = document.getElementById("frame-list");
  list.innerHTML = "";
  filteredIdx.forEach((fIdx, pos) => {
    const f = allFrames[fIdx];
    const div = document.createElement("div");
    div.className = "frame-item" + (pos === curPos ? " active" : "");
    const statusBadge = f.reviewed
      ? `<span class="badge-rev">✓ Перевірено</span>`
      : `<span class="badge-unc">Unc: ${f.uncertainty_score.toFixed(1)}</span>`;
    div.innerHTML = `
      <div><b>[${f.split}]</b> ${f.stem.replace("_frame_", " #")}</div>
      <div class="meta">
        <span>Авто: ${f.objects.filter(o => o.included).length} | Rev: ${f.n_needs_review_included} | Cand: ${f.n_rejected_candidates}</span>
        ${statusBadge}
      </div>`;
    div.onclick = () => loadFrame(pos);
    list.appendChild(div);
  });
}

function curFrame() {
  if (!filteredIdx.length) return null;
  return allFrames[filteredIdx[curPos]];
}

function loadFrame(pos) {
  if (pos < 0 || pos >= filteredIdx.length) return;
  curPos = pos;
  undoStack = [];
  renderSidebar();
  const f = curFrame();
  imgObj = new Image();
  imgObj.onload = () => {
    cv.width = imgObj.naturalWidth;
    cv.height = imgObj.naturalHeight;
    draw();
  };
  imgObj.src = "/files/" + f.image_path;
  updateStatus();
}

function updateStatus(msg) {
  const f = curFrame();
  if (!f) return;
  const inc = f.objects.filter(o => o.included).length;
  const cands = f.objects.filter(o => !o.included).length;
  document.getElementById("info-text").textContent =
    msg || `${curPos + 1}/${filteredIdx.length} | ${f.stem} | Активних боксів: ${inc} | Кандидатів: ${cands} | Consensus: ${(f.consensus_ratio * 100).toFixed(0)}%`;
}

function draw() {
  if (!imgObj.complete) return;
  ctx.clearRect(0, 0, cv.width, cv.height);
  ctx.drawImage(imgObj, 0, 0);
  const f = curFrame();
  if (!f) return;

  for (const o of f.objects) {
    const [x1, y1, x2, y2] = o.box_xyxy;
    ctx.save();
    if (!o.included) {
      ctx.strokeStyle = "#ff4444";
      ctx.lineWidth = 2;
      ctx.setLineDash([5, 4]);
    } else if (o.source === "consensus") {
      ctx.strokeStyle = "#00ff44";
      ctx.lineWidth = 2;
    } else if (o.source === "manual") {
      ctx.strokeStyle = "#58a6ff";
      ctx.lineWidth = 2.2;
    } else {
      ctx.strokeStyle = "#ffd700";
      ctx.lineWidth = 2.2;
    }
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    ctx.restore();
  }

  if (isDragging && dragStart && dragCur) {
    ctx.save();
    ctx.strokeStyle = "#58a6ff";
    ctx.lineWidth = 2;
    ctx.strokeRect(
      Math.min(dragStart.x, dragCur.x),
      Math.min(dragStart.y, dragCur.y),
      Math.abs(dragCur.x - dragStart.x),
      Math.abs(dragCur.y - dragStart.y)
    );
    ctx.restore();
  }
}

function canvasCoords(e) {
  const r = cv.getBoundingClientRect();
  return {
    x: (e.clientX - r.left) * (cv.width / r.width),
    y: (e.clientY - r.top) * (cv.height / r.height),
  };
}

function findBoxAt(pt) {
  const f = curFrame();
  if (!f) return -1;
  let bestIdx = -1;
  let bestArea = Infinity;
  f.objects.forEach((o, idx) => {
    const [x1, y1, x2, y2] = o.box_xyxy;
    if (pt.x >= x1 && pt.x <= x2 && pt.y >= y1 && pt.y <= y2) {
      const a = (x2 - x1) * (y2 - y1);
      if (a < bestArea) {
        bestArea = a;
        bestIdx = idx;
      }
    }
  });
  return bestIdx;
}

cv.addEventListener("mousedown", (e) => {
  if (e.button !== 0) return;
  dragStart = canvasCoords(e);
  dragCur = dragStart;
  isDragging = true;
});

cv.addEventListener("mousemove", (e) => {
  const pt = canvasCoords(e);
  if (isDragging) {
    dragCur = pt;
    draw();
    return;
  }
  const idx = findBoxAt(pt);
  const hoverEl = document.getElementById("hover-text");
  if (idx >= 0) {
    const o = curFrame().objects[idx];
    hoverEl.textContent = `source=${o.source} | included=${o.included} | GDINO=${o.gdino_score ?? "-"} | OWLv2=${o.owlv2_score ?? "-"}`;
  } else {
    hoverEl.textContent = "Клік по боксу — увімкнути/вимкнути | Затиснути мишу — намалювати новий бокс";
  }
});

cv.addEventListener("mouseup", (e) => {
  if (!isDragging) return;
  isDragging = false;
  const end = canvasCoords(e);
  const dx = Math.abs(end.x - dragStart.x);
  const dy = Math.abs(end.y - dragStart.y);
  const f = curFrame();
  if (!f) return;

  if (dx >= 5 && dy >= 5) {
    undoStack.push(JSON.parse(JSON.stringify(f.objects)));
    const x1 = Math.max(0, Math.min(dragStart.x, end.x));
    const y1 = Math.max(0, Math.min(dragStart.y, end.y));
    const x2 = Math.min(cv.width, Math.max(dragStart.x, end.x));
    const y2 = Math.min(cv.height, Math.max(dragStart.y, end.y));
    f.objects.push({
      id: Date.now(),
      box_xyxy: [x1, y1, x2, y2],
      source: "manual",
      gdino_score: null,
      owlv2_score: null,
      confidence: 1.0,
      needs_review: false,
      included: true,
    });
  } else {
    const idx = findBoxAt(end);
    if (idx >= 0) {
      undoStack.push(JSON.parse(JSON.stringify(f.objects)));
      const o = f.objects[idx];
      if (o.source === "manual") {
        f.objects.splice(idx, 1);
      } else {
        o.included = !o.included;
        o.needs_review = false;
      }
    }
  }
  draw();
  updateStatus();
});

function undoAction() {
  const f = curFrame();
  if (f && undoStack.length > 0) {
    f.objects = undoStack.pop();
    draw();
    updateStatus("Скасовано останню зміну");
  }
}

async function saveCurrent(advance = false) {
  const f = curFrame();
  if (!f) return;
  f.reviewed = true;
  const res = await fetch("/api/save", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ stem: f.stem, split: f.split, objects: f.objects }),
  });
  const out = await res.json();
  renderSidebar();
  updateStatus(`Збережено ${out.saved_boxes} боксів у ${f.label_path}`);
  if (advance && curPos + 1 < filteredIdx.length) {
    loadFrame(curPos + 1);
  }
}

function prevFrame() { if (curPos > 0) loadFrame(curPos - 1); }
function nextFrame() { if (curPos + 1 < filteredIdx.length) loadFrame(curPos + 1); }

window.addEventListener("keydown", (e) => {
  if (e.key === "a" || e.key === "A" || e.key === "ArrowLeft") prevFrame();
  else if (e.key === "d" || e.key === "D" || e.key === "ArrowRight") nextFrame();
  else if (e.key === "s" || e.key === "S" || e.key === " ") { e.preventDefault(); saveCurrent(true); }
  else if (e.key === "z" || e.key === "Z") undoAction();
});

init();
</script>
</body>
</html>
"""


class ReviewHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return

    def _send_json(self, payload: dict, status=HTTPStatus.OK):
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/":
            raw = HTML_PAGE.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return

        if parsed.path == "/api/frames":
            data = json.loads(META_PATH.read_text(encoding="utf-8"))
            self._send_json(data)
            return

        if parsed.path.startswith("/files/"):
            rel = unquote(parsed.path[len("/files/") :])
            target = (ROOT_DIR / rel).resolve()
            if not str(target).startswith(str(ROOT_DIR)) or not target.is_file():
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            raw = target.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return

        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self):
        if self.path != "/api/save":
            self.send_error(HTTPStatus.NOT_FOUND)
            return

        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        stem = body["stem"]
        split = body["split"]
        updated_objects = body["objects"]

        meta = json.loads(META_PATH.read_text(encoding="utf-8"))
        saved_boxes = 0
        for fm in meta["frames"]:
            if fm["stem"] == stem and fm["split"] == split:
                w, h = fm["width"], fm["height"]
                yolo_lines = []
                for obj in updated_objects:
                    x1, y1, x2, y2 = obj["box_xyxy"]
                    x1, x2 = max(0.0, min(float(w), x1)), max(0.0, min(float(w), x2))
                    y1, y2 = max(0.0, min(float(h), y1)), max(0.0, min(float(h), y2))
                    bw = (x2 - x1) / w
                    bh = (y2 - y1) / h
                    cx = (x1 + x2) / (2.0 * w)
                    cy = (y1 + y2) / (2.0 * h)
                    obj["box_xyxy"] = [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)]
                    obj["yolo_xywh"] = [round(cx, 6), round(cy, 6), round(bw, 6), round(bh, 6)]
                    if obj.get("included") and bw > 0.001 and bh > 0.001:
                        yolo_lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

                lbl_path = ROOT_DIR / fm["label_path"]
                lbl_path.write_text("\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8")
                fm["objects"] = updated_objects
                fm["n_included"] = len(yolo_lines)
                fm["reviewed"] = True
                saved_boxes = len(yolo_lines)
                break

        META_PATH.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        self._send_json({"ok": True, "saved_boxes": saved_boxes})


def main():
    parser = argparse.ArgumentParser(description="Interactive review UI for uncertain auto-labeled frames.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    if not META_PATH.exists():
        raise SystemExit(f"Не знайдено {META_PATH}. Спочатку виконайте Крок 2.2 у logs.ipynb.")

    server = ThreadingHTTPServer((args.host, args.port), ReviewHandler)
    print(f"Інспектор розмітки запущено: http://{args.host}:{args.port}")
    print("Натисніть Ctrl+C для зупинки.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nЗупинено.")


if __name__ == "__main__":
    main()
