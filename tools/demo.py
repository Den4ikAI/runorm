#!/usr/bin/env python3
"""Веб-демо нормализации: потыкать руками и увидеть, что сработало.

Без зависимостей — только стандартная библиотека. Показывает не просто
результат, а каждую правку: какое правило её поставило и с какой
уверенностью, чтобы по выводу было видно, где ошибся детектор, где
словарь, а где модель. Поддерживает переключение между `base`
(RuModernBERT ONNX), `lite` (11 МБ INT8 на чистом NumPy) и `rules`.

    .venv/bin/python tools/demo.py                  # http://127.0.0.1:8765
    .venv/bin/python tools/demo.py --model lite     # старт с lite
    .venv/bin/python tools/demo.py --port 9000 --host 0.0.0.0
"""

import argparse
import json
import sys
import threading
import time
import traceback
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, "src")
from runorm.pipeline import RUNorm  # noqa: E402

EXAMPLES = [
    "Оплатите 2 870,15 ₽ до 10.12 за квартиру.",
    "Давление 751 мм рт. ст., пульс 72 уд/мин.",
    "Грузчики приедут к д. 16 по пр-ту Металлургов.",
    "Для заправки хватит 1 ст. л. уксуса.",
    "Осталось 500 Гб на диске, канал 100 Мбит/с.",
    "8 марта вылетаем в 09:45 рейсом SU-1333.",
    "Подробности в п. 1 ст. 432 ГК РФ.",
    "Температура −5 °C, влажность 100%.",
    "Прошло 3 суток, встретил 2 друзей.",
    "Тариф 2,89 ₽/кВт·ч действует с 23:00 до 07:00.",
    "В 1941–1945 гг. завод работал; дозировка 30 мг №20.",
    "По данным МВД и ФСБ, соглашения СНГ действуют.",
]

#: цвет по источнику правки — видно, кто принял решение
COLORS = {
    "clf": "#7aa2f7", "measure": "#9ece6a", "render": "#9ece6a",
    "abbr_reader": "#e0af68", "abbr_hyph": "#e0af68", "abbr_dict": "#bb9af7",
    "abbr_money": "#bb9af7", "latin_dict": "#7dcfff",
    "latin_letters": "#7dcfff", "latin_tag": "#f7768e", "latin_ctc": "#f7768e",
    "multi_unit": "#9ece6a", "rule_date_adverbial": "#9ece6a",
    "rule_slot_nomn": "#9ece6a", "rule_head_abbr": "#e0af68",
    "rule_century": "#e0af68", "acronym_expand": "#bb9af7",
    "acronym_phonetic": "#7dcfff",
}

PAGE = """<!doctype html>
<html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RUNorm v2.1 — демо</title>
<style>
 :root { color-scheme: dark; }
 * { box-sizing: border-box; }
 body { margin:0; background:#16161e; color:#c0caf5;
        font:15px/1.55 -apple-system,"Segoe UI",Roboto,sans-serif; }
 .wrap { max-width:1000px; margin:0 auto; padding:28px 20px 60px; }
 .hdr { display:flex; align-items:center; justify-content:space-between;
        gap:12px; flex-wrap:wrap; margin-bottom:4px; }
 h1 { font-size:19px; font-weight:600; margin:0; letter-spacing:.2px; }
 .sub { color:#565f89; font-size:13px; margin-bottom:20px; }
 .seg { display:inline-flex; background:#1a1b26; border:1px solid #2f334d;
        border-radius:8px; padding:3px; gap:3px; }
 .seg button { background:transparent; color:#a9b1d6; border:0;
        border-radius:6px; padding:5px 12px; font-size:13px; font-weight:500;
        cursor:pointer; }
 .seg button:hover { color:#c0caf5; background:#20212e; }
 .seg button.active { background:#7aa2f7; color:#16161e; font-weight:600; }
 textarea { width:100%; min-height:104px; padding:13px 15px; resize:vertical;
   background:#1a1b26; color:#c0caf5; border:1px solid #2f334d; border-radius:9px;
   font:15px/1.5 inherit; outline:none; }
 textarea:focus { border-color:#7aa2f7; }
 .row { display:flex; gap:10px; align-items:center; margin:12px 0 0; flex-wrap:wrap; }
 button.go { background:#7aa2f7; color:#16161e; border:0; border-radius:8px;
   padding:9px 20px; font-size:14px; font-weight:600; cursor:pointer; }
 button.go:hover { background:#8fb3ff; }
 button.go:disabled { opacity:.5; cursor:default; }
 .hint { color:#565f89; font-size:12.5px; }
 label.sw { display:flex; gap:6px; align-items:center; color:#a9b1d6;
   font-size:13px; cursor:pointer; user-select:none; }
 select { background:#1a1b26; color:#c0caf5; border:1px solid #2f334d;
   border-radius:6px; padding:4px 8px; font-size:13px; outline:none; }
 select:focus { border-color:#7aa2f7; }
 .out { margin-top:22px; background:#1a1b26; border:1px solid #2f334d;
   border-radius:9px; padding:16px 18px; font-size:17px; line-height:1.6;
   min-height:58px; white-space:pre-wrap; word-wrap:break-word; }
 .out.empty { color:#414868; font-size:14px; }
 .meta { color:#565f89; font-size:12.5px; margin-top:8px; }
 .badge { display:inline-block; padding:1px 7px; border-radius:5px;
   font-size:11.5px; font-family:ui-monospace,monospace; background:#20212e;
   color:#7aa2f7; margin-right:6px; }
 table { width:100%; border-collapse:collapse; margin-top:18px; font-size:13.5px; }
 th { text-align:left; color:#565f89; font-weight:500; padding:6px 10px 6px 0;
      border-bottom:1px solid #2f334d; font-size:12px; text-transform:uppercase;
      letter-spacing:.4px; }
 td { padding:7px 10px 7px 0; border-bottom:1px solid #20212e;
      vertical-align:top; }
 td.src { color:#f7768e; font-family:ui-monospace,monospace; white-space:nowrap; }
 td.dst { color:#9ece6a; }
 .tag { display:inline-block; padding:1px 7px; border-radius:5px;
   font-size:11.5px; font-family:ui-monospace,monospace; background:#20212e; }
 .score { color:#565f89; font-family:ui-monospace,monospace; font-size:12.5px; }
 .chips { display:flex; flex-wrap:wrap; gap:7px; margin-top:16px; }
 .chip { background:#1a1b26; border:1px solid #2f334d; color:#7dcfff;
   border-radius:20px; padding:5px 13px; font-size:12.5px; cursor:pointer; }
 .chip:hover { border-color:#7dcfff; }
 .err { color:#f7768e; font-family:ui-monospace,monospace; font-size:12.5px;
   white-space:pre-wrap; }
 mark { background:#2d3f5e; color:#c0caf5; border-radius:3px; padding:0 2px; }
</style></head><body><div class="wrap">
<div class="hdr">
  <h1>RUNorm v2.1 — нормализация</h1>
  <div class="seg" id="models" title="Выбор модели">
    <button type="button" data-model="base">base · ONNX</button>
    <button type="button" data-model="lite">lite · 15 МБ</button>
    <button type="button" data-model="rules">rules · без ML</button>
  </div>
</div>
<div class="sub">Правила находят и предлагают, модель выбирает. Ниже видно,
кто принял каждое решение.</div>

<textarea id="t" placeholder="Вставьте текст с числами, деньгами, датами, сокращениями…"></textarea>
<div class="row">
  <button class="go" id="go">Нормализовать</button>
  <span class="hint">Ctrl+Enter</span>
  <span style="flex:1"></span>
  <label class="sw">аббр.:
    <select id="acr">
      <option value="keep">оставлять (СНГ)</option>
      <option value="phonetic">фонетика (эс эн гэ)</option>
      <option value="expand">раскрывать</option>
    </select>
  </label>
  <label class="sw"><input type="checkbox" id="dec"> дробь как «два и пять»</label>
  <label class="sw"><input type="checkbox" id="cel" checked> «°C» = градусов цельсия</label>
</div>

<div class="out empty" id="out">Результат появится здесь.</div>
<div class="meta" id="meta"></div>
<div id="tbl"></div>

<div class="chips" id="chips"></div>
</div>
<script>
const EX = __EXAMPLES__;
let currentModel = __DEFAULT_MODEL__;

const chips = document.getElementById('chips');
EX.forEach(s => { const b = document.createElement('div');
  b.className = 'chip'; b.textContent = s;
  b.onclick = () => { document.getElementById('t').value = s; run(); };
  chips.appendChild(b); });

function setModel(m) {
  currentModel = m;
  document.querySelectorAll('#models button').forEach(b => {
    b.classList.toggle('active', b.dataset.model === m);
  });
}
setModel(currentModel);
document.querySelectorAll('#models button').forEach(b => {
  b.onclick = () => { setModel(b.dataset.model); run(); };
});

const esc = s => s.replace(/[&<>"]/g, c =>
  ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));

async function run() {
  const text = document.getElementById('t').value;
  const out = document.getElementById('out');
  const btn = document.getElementById('go');
  if (!text.trim()) { out.className = 'out empty';
    out.textContent = 'Результат появится здесь.';
    document.getElementById('tbl').innerHTML = '';
    document.getElementById('meta').innerHTML = ''; return; }
  btn.disabled = true; out.className = 'out'; out.textContent = '…';
  try {
    const r = await fetch('/api/norm', { method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text,
        model: currentModel,
        decimal_style: document.getElementById('dec').checked ? 'short' : 'full',
        celsius_scale: document.getElementById('cel').checked,
        acronyms: document.getElementById('acr').value }) });
    const d = await r.json();
    if (d.error) { out.innerHTML = '<div class="err">' + esc(d.error) + '</div>';
      document.getElementById('tbl').innerHTML = ''; return; }
    out.textContent = d.text;
    document.getElementById('meta').innerHTML =
      '<span class="badge">' + esc(d.model) + '</span>' +
      d.edits.length + ' правок · ' + d.ms + ' мс';
    if (!d.edits.length) { document.getElementById('tbl').innerHTML = ''; return; }
    let h = '<table><tr><th>в тексте</th><th>прочитано</th>' +
            '<th>правило</th><th>решил</th><th>уверенность</th></tr>';
    for (const e of d.edits) {
      // Уверенность показываем ТОЛЬКО там, где выбирала модель. У
      // правила единица в этом поле — значение по умолчанию, а не
      // «модель уверена на 100%».
      const byModel = e.by === 'model';
      h += '<tr><td class="src">' + esc(e.before) +
        '</td><td class="dst">' + esc(e.after) +
        '</td><td><span class="tag" style="color:' + e.color + '">' +
        esc(e.module) + '</span></td><td class="score">' +
        (byModel ? 'модель' : 'правило') + '</td><td class="score">' +
        (byModel && e.score !== null ? e.score.toFixed(3) : '—') +
        '</td></tr>';
    }
    document.getElementById('tbl').innerHTML = h + '</table>';
  } catch (err) {
    out.innerHTML = '<div class="err">' + esc(String(err)) + '</div>';
  } finally { btn.disabled = false; }
}
document.getElementById('go').onclick = run;
document.getElementById('t').addEventListener('keydown', e => {
  if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) { e.preventDefault(); run(); } });
document.getElementById('dec').onchange = run;
document.getElementById('cel').onchange = run;
document.getElementById('acr').onchange = run;
</script></body></html>"""


class Engine:
    """Один экземпляр RUNorm на каждую модель (`base`, `lite`, `rules`).

    Политики (`decimal_style`, `celsius_scale`, `acronyms`) обновляются
    на лету под замком — смена чекбокса не пересоздаёт веса и не ест RAM.
    """

    def __init__(self, root):
        self.root = root
        self.cache = {}
        self.locks = {}
        self._init_lock = threading.Lock()

    def get(self, model="base"):
        if model not in ("base", "lite", "rules"):
            model = "base"
        with self._init_lock:
            if model not in self.cache:
                if model == "rules":
                    self.cache[model] = RUNorm(self.root, ml=False)
                else:
                    self.cache[model] = RUNorm(self.root, ml=True, model=model)
                self.locks[model] = threading.Lock()
            return self.cache[model], self.locks[model]

    def norm(self, text, model="base", decimal_style="full",
             celsius_scale=True, acronyms="keep"):
        rn, lock = self.get(model)
        with lock:
            rn.policy["decimal_style"] = (
                "short" if decimal_style == "short" else "full")
            rn.policy["celsius_scale"] = bool(celsius_scale)
            rn.policy["acronyms"] = (
                acronyms if acronyms in ("keep", "phonetic", "expand")
                else "keep")
            t0 = time.perf_counter()
            res = rn.norm(text)
            ms = round((time.perf_counter() - t0) * 1000, 1)
        return res, ms


def make_handler(engine, default_model="base", logpath=None):
    lock = threading.Lock()

    def jlog(rec):
        """Запрос -> строка JSONL. Пишем под замком: сервер потоковый.

        Логируем ТЕКСТ, а не только строку запроса: демо дают потыкать
        живым людям, и то, что они приносят, — самый дешёвый источник
        настоящих случаев. Без этого после показа не остаётся ничего:
        `log_message` в BaseHTTPRequestHandler здесь заглушён, и до
        этой правки не писалось вообще ничего.
        """
        if not logpath:
            return
        rec["t"] = datetime.now().isoformat(timespec="seconds")
        line = json.dumps(rec, ensure_ascii=False)
        with lock:
            with open(logpath, "a", encoding="utf-8") as f:
                f.write(line + "\n")

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):          # тише в консоли
            pass

        def _send(self, code, body, ctype):
            data = body.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype + "; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path.split("?")[0] not in ("/", "/index.html"):
                self._send(404, "not found", "text/plain")
                return
            page = (PAGE
                    .replace("__EXAMPLES__", json.dumps(EXAMPLES,
                                                        ensure_ascii=False))
                    .replace("__DEFAULT_MODEL__", json.dumps(default_model)))
            self._send(200, page, "text/html")

        def do_POST(self):
            if self.path != "/api/norm":
                self._send(404, "{}", "application/json")
                return
            try:
                n = int(self.headers.get("Content-Length") or 0)
                req = json.loads(self.rfile.read(n) or b"{}")
                text = (req.get("text") or "")[:4000]
                model = req.get("model") or default_model
                if model not in ("base", "lite", "rules"):
                    model = default_model
                res, ms = engine.norm(
                    text,
                    model=model,
                    decimal_style=req.get("decimal_style") or "full",
                    celsius_scale=req.get("celsius_scale", True),
                    acronyms=req.get("acronyms") or "keep",
                )
                edits = [{
                    "before": e.before, "after": e.after,
                    "module": e.module, "color": COLORS.get(e.module, "#a9b1d6"),
                    # Кто решил. У правила выбора не было, и его score —
                    # единица по умолчанию, а не уверенность; показывать
                    # её в одной колонке с софтмаксом модели значит
                    # предлагать сравнивать несравнимое.
                    "by": getattr(e, "by", "rule"),
                    "score": (round(float(e.score), 4)
                              if getattr(e, "score", None) is not None else None),
                } for e in res.edits]
                jlog({"model": model, "text": text, "got": res.text, "ms": ms,
                      "edits": len(edits)})
                self._send(200, json.dumps(
                    {"model": model, "text": res.text, "edits": edits, "ms": ms},
                    ensure_ascii=False), "application/json")
            except Exception:
                jlog({"text": text if "text" in dir() else None,
                      "error": traceback.format_exc()[-400:]})
                self._send(200, json.dumps({"error": traceback.format_exc()},
                                           ensure_ascii=False),
                           "application/json")
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1",
                    help="0.0.0.0 — открыть для других машин в сети")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--root", default=".")
    ap.add_argument("--model", choices=("base", "lite", "rules"),
                    default="base",
                    help="модель по умолчанию при открытии страницы")
    ap.add_argument("--log", default=None,
                    help="JSONL-журнал запросов: что принесли и что вышло")
    args = ap.parse_args()

    engine = Engine(args.root)
    print(f"загружаю модель {args.model}…", flush=True)
    engine.norm("Тест 12 ст. УК РФ.", model=args.model)
    srv = ThreadingHTTPServer(
        (args.host, args.port),
        make_handler(engine, default_model=args.model, logpath=args.log))
    shown = "127.0.0.1" if args.host in ("0.0.0.0", "") else args.host
    print(f"готово: http://{shown}:{args.port}  (Ctrl+C — остановить)",
          flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nостановлено")


if __name__ == "__main__":
    main()
