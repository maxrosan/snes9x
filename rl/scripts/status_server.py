"""Pagina de status de um treino, para acompanhar pelo navegador (ex.: proxy do RunPod na porta 8000).

Uso: python scripts/status_server.py --name ppo_runpod [--port 8000] [--no-live]

  /            partida ao vivo (o modelo mais novo jogando em tempo real) e o resumo (atualiza sozinho a cada 60 s):
               tabela por blocos, curva, log, videos
  /live.mjpg   a partida ao vivo (MJPEG, 30 fps); /live.json placar, adversario, nivel e rodada do modelo
  /curva.png   grafico de recompensa, saldo de gols e posse
  /files/...   arquivos do treino (videos, progress.csv, train.log, modelos)
"""

import argparse
import csv
import html
import io
import json
import sys
import time
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from live_player import LivePlayer  # noqa: E402

RUNS = Path(__file__).resolve().parents[1] / "runs"
COLS = ["recompensa", "gols_bra", "gols_arg", "posse_bra", "posse_arg"]
EV = ["chutes_bra", "chutes_arg", "passes_bra", "passes_arg", "roubadas_bra", "roubadas_arg"]


def load(run: Path):
    p = run / "progress.csv"
    if not p.exists():
        return [], np.zeros((0, 5))
    rows = list(csv.DictReader(open(p)))
    return rows, np.array([[float(r[c]) for c in COLS] for r in rows]) if rows else np.zeros((0, 5))


def curve_png(data: np.ndarray) -> bytes:
    W, H, pad = 900, 360, 50
    im = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(im)
    if len(data) < 2:
        d.text((pad, H // 2), "aguardando rodadas...", fill=(0, 0, 0))
    else:
        k = max(1, len(data) // 40)
        sm = np.array([data[max(0, i - k):i + 1].mean(0) for i in range(len(data))])
        series = [("recompensa", sm[:, 0], (30, 90, 200)), ("saldo de gols", sm[:, 1] - sm[:, 2], (200, 60, 40)),
                  ("posse BRA", sm[:, 3], (30, 150, 60))]
        lo = min(s.min() for _, s, _ in series)
        hi = max(s.max() for _, s, _ in series)
        hi = hi if hi > lo else lo + 1

        def xy(i, v):
            return pad + (W - 2 * pad) * i / (len(data) - 1), H - pad - (H - 2 * pad) * (v - lo) / (hi - lo)

        if lo < 0 < hi:
            d.line([xy(0, 0), xy(len(data) - 1, 0)], fill=(190, 190, 190))
        for n, (label, s, col) in enumerate(series):
            d.line([xy(i, v) for i, v in enumerate(s)], fill=col, width=2)
            d.text((pad + 10 + 170 * n, 12), label, fill=col)
        d.text((pad, H - 30), f"rodadas 1..{len(data)} (media movel)", fill=(0, 0, 0))
        d.text((5, pad - 8), f"{hi:.2f}", fill=(0, 0, 0))
        d.text((5, H - pad - 8), f"{lo:.2f}", fill=(0, 0, 0))
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


def ev_cells(rows) -> str:
    """Chutes, passes e roubadas (BRA x ARG, media por partida); vazio em treinos antigos sem essas colunas."""
    out = ""
    for a, b in zip(EV[::2], EV[1::2]):
        vals = [(float(r[a]), float(r[b])) for r in rows if r.get(a) not in (None, "")]
        out += f"<td>{np.mean([v[0] for v in vals]):.1f} x {np.mean([v[1] for v in vals]):.1f}</td>" if vals else "<td>-</td>"
    return out


LIVE_HTML = """<h2>Ao vivo</h2>
<p id=liveinfo>conectando...</p>
<img id=live src="live.mjpg" alt="partida ao vivo" style="width:768px;image-rendering:pixelated;background:#000">
<p style="color:#666;font-size:90%">O modelo mais novo do treino (recarregado a cada partida) jogando partidas de
1 minuto em tempo real, contra um adversario e um nivel sorteados. So roda enquanto esta pagina esta aberta.</p>
<script>
async function li(){try{const r=await fetch('live.json',{cache:'no-store'});const j=await r.json();
 const e=document.getElementById('liveinfo');
 if(j.estado==='jogando'||j.estado==='fim da partida'){e.innerHTML='<b>Brasil '+j.placar[0]+' x '+j.placar[1]+' '+
  j.adversario+'</b> &middot; nivel '+j.nivel+' &middot; '+j.segundos+' s &middot; partida '+j.partida+
  ' &middot; modelo da rodada '+j.modelo_rodada+(j.estado==='fim da partida'?' &middot; fim':'');}
 else e.textContent=j.estado;}catch(x){}}
setInterval(li,1000);li();
async function rs(){try{const r=await fetch('resumo',{cache:'no-store'});document.getElementById('resumo').innerHTML=await r.text();}catch(x){}}
setInterval(rs,60000);
document.getElementById('live').onerror=function(){setTimeout(()=>{this.src='live.mjpg?t='+Date.now()},3000)};
</script>"""

# com --no-live: so o resumo, atualizado a cada 60 s, sem partida ao vivo (nao gasta CPU do PC do treino)
REFRESH_HTML = """<script>
async function rs(){try{const r=await fetch('resumo',{cache:'no-store'});document.getElementById('resumo').innerHTML=await r.text();}catch(x){}}
setInterval(rs,60000);
</script>"""


def page(run: Path, name: str, live: bool = True) -> str:
    return ("<!doctype html><html><head><meta charset=utf-8>"
            "<meta name=viewport content='width=device-width'><title>snesrl " + html.escape(name) + "</title>"
            "<style>body{font-family:sans-serif;max-width:960px;margin:16px auto;padding:0 16px}"
            "table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:4px 10px;text-align:right}"
            "img{max-width:100%}pre{background:#f4f4f4;padding:8px;overflow-x:auto}.warn{color:#b00}</style>"
            f"</head><body><h1>Treino {html.escape(name)}</h1>" + (LIVE_HTML if live else REFRESH_HTML)
            + "<div id=resumo>" + summary(run) + "</div></body></html>")


def summary(run: Path) -> str:
    rows, data = load(run)
    parts = []
    if rows:
        last = rows[-1]
        matches = sum(int(r["partidas"]) for r in rows)
        parts.append(f"<p><b>{len(rows)}</b> rodadas, <b>{matches}</b> partidas de 1 min, "
                     f"{float(last['horas']):.2f} h de treino. Ultima rodada: recompensa {float(last['recompensa']):+.2f}, "
                     f"gols {float(last['gols_bra']):.2f} x {float(last['gols_arg']):.2f}, "
                     f"posse BRA {float(last['posse_bra']):.0%}"
                     + (f", <b>nivel {last['nivel']}</b>" if last.get("nivel") else "") + ".</p>")
        by_lv = {}
        for r in rows[-150:]:
            if r.get("nivel"):
                by_lv.setdefault(r["nivel"], []).append(r)
        if by_lv:
            trs = "".join(
                f"<tr><td>{lv}</td><td>{len(rs)}</td><td>{np.mean([float(r['gols_bra']) for r in rs]):.2f} x "
                f"{np.mean([float(r['gols_arg']) for r in rs]):.2f}</td>"
                f"<td>{np.mean([float(r['vitorias']) for r in rs]):.0%} / {np.mean([float(r['empates']) for r in rs]):.0%} / "
                f"{np.mean([float(r['derrotas']) for r in rs]):.0%}</td></tr>"
                for lv, rs in sorted(by_lv.items()))
            parts.append("<h2>Por nivel (ultimas 150 rodadas)</h2><table><tr><th>nivel</th><th>rodadas</th>"
                         "<th>gols BRA x ADV</th><th>V / E / D</th></tr>" + trs + "</table>")
            last_lv = "".join(f"<td>{r['nivel']}</td>" for r in rows[-20:])
            last_g = "".join(f"<td>{float(r['gols_bra']):.2f}</td>" for r in rows[-20:])
            parts.append("<h2>Ultimas rodadas</h2><table><tr><th>rodada</th>"
                         + "".join(f"<td>{r['rodada']}</td>" for r in rows[-20:]) + f"</tr><tr><th>nivel</th>{last_lv}</tr>"
                         f"<tr><th>gols BRA</th>{last_g}</tr></table>")
        block = 25
        trs = []
        for i in range(0, len(rows), block):
            m = data[i:i + block].mean(0)
            trs.append(f"<tr><td>{rows[i]['rodada']}-{rows[min(i + block, len(rows)) - 1]['rodada']}</td>"
                       f"<td>{m[0]:+.2f}</td><td>{m[1]:.2f} x {m[2]:.2f}</td><td>{m[1] - m[2]:+.2f}</td>"
                       f"<td>{m[3]:.0%} / {m[4]:.0%}</td>" + ev_cells(rows[i:i + block]) + "</tr>")
        parts.append("<table><tr><th>rodadas</th><th>recompensa</th><th>gols BRA x ARG</th><th>saldo</th>"
                     "<th>posse BRA / ARG</th><th>chutes</th><th>passes</th><th>roubadas</th></tr>" + "".join(trs) + "</table>")
        bad = sum(int(r["linha_sem_gol"]) for r in rows), sum(int(r["suspeitos"]) for r in rows)
        if any(bad):
            parts.append(f"<p class=warn>Bolas na linha do gol sem placar: {bad[0]}; gols suspeitos: {bad[1]}</p>")
    else:
        parts.append("<p>Aguardando a primeira rodada...</p>")
    parts.append(f'<img src="curva.png?t={int(time.time())}" alt="curva">')
    vids = sorted((run / "videos").glob("*.mp4"))
    if vids:
        parts.append("<h2>Videos</h2><ul>" + "".join(
            f'<li><a href="files/videos/{v.name}">{v.name}</a> ({v.stat().st_size / 1e6:.0f} MB)</li>'
            for v in reversed(vids)) + "</ul>")
    log = run / "train.log"
    if log.exists():
        tail = log.read_text(errors="replace").splitlines()[-25:]
        parts.append("<h2>Log</h2><pre>" + html.escape("\n".join(tail)) + "</pre>")
    parts.append('<p><a href="files/">todos os arquivos</a> &middot; <a href="files/progress.csv">progress.csv</a></p>')
    return "".join(parts)


class Handler(SimpleHTTPRequestHandler):
    run: Path = None
    name: str = ""
    live: LivePlayer = None

    def stream(self):
        """MJPEG: um quadro JPEG atras do outro enquanto o navegador estiver ligado."""
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=quadro")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        seq = -1
        try:
            while True:
                self.live.touch()
                seq, jpg = self.live.wait_frame(seq)
                if jpg is None:
                    continue
                head = f"--quadro\r\nContent-Type: image/jpeg\r\nContent-Length: {len(jpg)}\r\n\r\n".encode()
                self.wfile.write(head + jpg + b"\r\n")
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def do_GET(self):
        path = self.path.split("?")[0]
        if path in ("/live.mjpg", "/live.json") and self.live is None:
            self.send_error(404, "partida ao vivo desligada (--no-live)")
            return
        if path == "/live.mjpg":
            return self.stream()
        if path in ("/", "/index.html"):
            body = page(self.run, self.name, live=self.live is not None).encode()
            ctype = "text/html; charset=utf-8"
        elif path == "/resumo":
            body = summary(self.run).encode()
            ctype = "text/html; charset=utf-8"
        elif path == "/live.json":
            self.live.touch()
            with self.live.lock:
                body = json.dumps(self.live.info).encode()
            ctype = "application/json"
        elif path == "/curva.png":
            body = curve_png(load(self.run)[1])
            ctype = "image/png"
        elif path.startswith("/files"):
            self.path = self.path[len("/files"):] or "/"
            return super().do_GET()
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-live", action="store_true",
                    help="sem a partida ao vivo: a pagina nao roda o emulador nem carrega o modelo")
    a = ap.parse_args()
    run = RUNS / a.name
    run.mkdir(parents=True, exist_ok=True)
    Handler.run, Handler.name = run, a.name
    Handler.live = None if a.no_live else LivePlayer(run)
    srv = ThreadingHTTPServer(("0.0.0.0", a.port), partial(Handler, directory=str(run)))
    srv.daemon_threads = True
    print(f"status em http://0.0.0.0:{a.port}/", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
