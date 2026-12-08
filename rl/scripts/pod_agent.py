"""Agente HTTP minimo que roda dentro do pod (porta AGENT_PORT, padrao 7001) para enviar arquivos e executar comandos
sem SSH (pods sem IP publico). Toda requisicao exige o cabecalho X-Token = variavel UPLOAD_TOKEN.

  PUT  /upload/<nome>         grava o corpo em /workspace/<nome>
  POST /run                   corpo = script bash; roda em segundo plano, devolve {"job": id}
  GET  /job/<id>              {"done": bool, "code": int|None, "output": "..."} (ultimos 20 kB)
  GET  /tar?path=<relativo>   tar.gz de /workspace/<relativo> (exclui modelos round_*.zip)

Usa so a biblioteca padrao (roda antes de qualquer pip install).
"""

import io
import json
import os
import subprocess
import tarfile
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

TOKEN = os.environ["UPLOAD_TOKEN"]
ROOT = "/workspace"
JOBS = {}


def run_job(jid, script):
    log = f"/tmp/job_{jid}.log"
    with open(log, "wb") as f:
        p = subprocess.run(["bash", "-lc", script], stdout=f, stderr=subprocess.STDOUT, cwd=ROOT)
    JOBS[jid]["code"] = p.returncode
    JOBS[jid]["done"] = True


class H(BaseHTTPRequestHandler):
    def _auth(self):
        if self.headers.get("X-Token") != TOKEN:
            self.send_response(403)
            self.end_headers()
            return False
        return True

    def _json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _body(self):
        n = int(self.headers.get("Content-Length", 0))
        buf = bytearray()
        while len(buf) < n:
            chunk = self.rfile.read(min(1 << 20, n - len(buf)))
            if not chunk:
                break
            buf += chunk
        return bytes(buf)

    def do_PUT(self):
        if not self._auth():
            return
        if not self.path.startswith("/upload/"):
            return self._json({"erro": "rota"}, 404)
        name = os.path.basename(self.path[len("/upload/"):])
        data = self._body()
        with open(os.path.join(ROOT, name), "wb") as f:
            f.write(data)
        self._json({"ok": True, "bytes": len(data), "arquivo": name})

    def do_POST(self):
        if not self._auth():
            return
        if self.path != "/run":
            return self._json({"erro": "rota"}, 404)
        jid = uuid.uuid4().hex[:8]
        JOBS[jid] = {"done": False, "code": None}
        threading.Thread(target=run_job, args=(jid, self._body().decode()), daemon=True).start()
        self._json({"job": jid})

    def do_GET(self):
        if not self._auth():
            return
        u = urlparse(self.path)
        if u.path.startswith("/job/"):
            jid = u.path[len("/job/"):]
            if jid not in JOBS:
                return self._json({"erro": "job"}, 404)
            try:
                with open(f"/tmp/job_{jid}.log", "rb") as f:
                    out = f.read()[-20000:].decode(errors="replace")
            except FileNotFoundError:
                out = ""
            return self._json({**JOBS[jid], "output": out})
        if u.path == "/tar":
            rel = parse_qs(u.query).get("path", [""])[0].strip("/")
            src = os.path.normpath(os.path.join(ROOT, rel))
            if not src.startswith(ROOT) or not os.path.exists(src):
                return self._json({"erro": "path"}, 404)
            buf = io.BytesIO()
            with tarfile.open(fileobj=buf, mode="w:gz") as tar:
                tar.add(src, arcname=os.path.basename(src),
                        filter=lambda ti: None if os.path.basename(ti.name).startswith("round_") else ti)
            body = buf.getvalue()
            self.send_response(200)
            self.send_header("Content-Type", "application/gzip")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self._json({"ok": True, "rotas": ["/upload/<nome>", "/run", "/job/<id>", "/tar?path="]})

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    # 8001 e outras portas ja sao usadas pelo nginx da imagem runpod/pytorch
    ThreadingHTTPServer(("0.0.0.0", int(os.environ.get("AGENT_PORT", "7001"))), H).serve_forever()
