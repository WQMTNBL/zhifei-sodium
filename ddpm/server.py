"""本地训练监控面板（标准库实现，零依赖）。

用法:
  python server.py --name mnist_v1 --port 8765 \
      --train-args "--data mnist --base 64 --steps 3000 --batch 128 --sample-every 500 --save-every 1000"

启动后会拉起 train.py（已有 checkpoint 会自动续训，没有则从头），
训练进程意外退出会自动重启（最多 5 次，从最新 checkpoint 续上）。
浏览器打开 http://127.0.0.1:8765 即可实时看进度、loss 曲线和采样图，页面每 1.5 秒自动刷新。
"""
import argparse
import csv
import glob
import json
import os
import re
import shlex
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

DDPM_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(DDPM_DIR)
OUT_DIR = os.path.join(ROOT, "out")
HTML_PATH = os.path.join(DDPM_DIR, "monitor.html")


class Trainer:
    def __init__(self, name: str, train_args: str, port: int):
        self.name = name
        self.args = train_args
        self.port = port
        self.total = self._parse_total(train_args)
        self.log_path = os.path.join(OUT_DIR, f"{name}_train.log")
        self.csv_path = os.path.join(OUT_DIR, f"{name}_log.csv")
        self.proc = None
        self.status = "starting"
        self.restarts = 0
        self.lock = threading.Lock()

    @staticmethod
    def _parse_total(train_args: str):
        toks = shlex.split(train_args)
        if "--steps" in toks:
            i = toks.index("--steps")
            if i + 1 < len(toks):
                try:
                    return int(toks[i + 1])
                except ValueError:
                    return None
        return None

    def command(self):
        return [sys.executable, "-u", os.path.join(DDPM_DIR, "train.py"),
                "--name", self.name] + shlex.split(self.args)

    def _is_done_in_log(self) -> bool:
        try:
            with open(self.log_path, "r", encoding="utf-8", errors="replace") as f:
                tail = f.readlines()[-5:]
            for ln in tail:
                m = re.search(r"\[done\] .* step (\d+)", ln)
                if m:
                    return int(m.group(1)) >= (self.total or 0)
            return False
        except FileNotFoundError:
            return False

    def launch(self):
        os.makedirs(OUT_DIR, exist_ok=True)
        logf = open(self.log_path, "a", encoding="utf-8")
        self.proc = subprocess.Popen(self.command(), cwd=DDPM_DIR,
                                     stdout=logf, stderr=subprocess.STDOUT)
        logf.close()
        self.status = "running"
        print(f"[server] launched pid={self.proc.pid} total={self.total}", flush=True)

    def start(self):
        with self.lock:
            if self._is_done_in_log():
                self.status = "done"
                print("[server] training already done, not launching", flush=True)
                return
            self.status = "starting"
            self.launch()

    def watch(self):
        while True:
            time.sleep(2)
            with self.lock:
                if self.proc is None:
                    continue
                rc = self.proc.poll()
                if rc is None:
                    continue
                if self._is_done_in_log():
                    self.status = "done"
                    self.proc = None
                    print(f"[server] training done rc={rc}", flush=True)
                    continue
                if self.restarts < 5:
                    self.restarts += 1
                    print(f"[server] train exited rc={rc}, restart {self.restarts}/5 from checkpoint", flush=True)
                    self.launch()
                else:
                    self.status = "crashed"
                    self.proc = None
                    print(f"[server] train exited rc={rc}, giving up", flush=True)

    def status_dict(self):
        points, step, loss, ms, elapsed = [], 0, None, None, 0.0
        try:
            with open(self.csv_path, "r", encoding="utf-8", errors="replace") as f:
                rows = list(csv.reader(f))[1:]
            for r in rows:
                if len(r) < 4:
                    continue
                try:
                    st, lo = int(float(r[0])), float(r[1])
                    points.append([st, lo])
                    step, loss, ms, elapsed = st, lo, float(r[2]), float(r[3])
                except ValueError:
                    continue
        except FileNotFoundError:
            pass
        total = self.total or 0
        eta = (total - step) * ms / 1000.0 if (ms and total > step) else None

        images = []
        pat = re.compile(rf"^{re.escape(self.name)}_step(\d+)\.png$")
        for p in glob.glob(os.path.join(OUT_DIR, f"{self.name}_step*.png")):
            m = pat.match(os.path.basename(p))
            if m:
                bn = os.path.basename(p)
                images.append({"name": bn, "step": int(m.group(1)),
                               "url": f"/img/{bn}?t={int(os.path.getmtime(p))}"})
        images.sort(key=lambda d: d["step"])

        log_lines = []
        try:
            with open(self.log_path, "r", encoding="utf-8", errors="replace") as f:
                log_lines = [ln.rstrip() for ln in f.readlines()[-8:]]
        except FileNotFoundError:
            pass

        return {"name": self.name, "status": self.status, "step": step, "total": total,
                "progress": (step / total) if total else 0.0, "loss": loss, "ms": ms,
                "elapsed": elapsed, "eta": eta, "points": points, "images": images,
                "log": log_lines, "restarts": self.restarts,
                "pid": self.proc.pid if self.proc else None}


class Handler(BaseHTTPRequestHandler):
    trainer = None

    def log_message(self, *a):
        pass

    def _send(self, code, body: bytes, ctype: str):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path in ("/", "/index.html"):
            with open(HTML_PATH, "rb") as f:
                self._send(200, f.read(), "text/html; charset=utf-8")
        elif path == "/api/status":
            body = json.dumps(self.trainer.status_dict(), ensure_ascii=False).encode("utf-8")
            self._send(200, body, "application/json; charset=utf-8")
        elif path.startswith("/img/"):
            fn = os.path.basename(path[5:])
            fp = os.path.join(OUT_DIR, fn)
            if re.match(r"^[\w\-\.]+\.png$", fn) and os.path.isfile(fp):
                with open(fp, "rb") as f:
                    self._send(200, f.read(), "image/png")
            else:
                self._send(404, b"not found", "text/plain")
        else:
            self._send(404, b"not found", "text/plain")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--train-args", default="")
    ap.add_argument("--no-launch", action="store_true")
    args = ap.parse_args()

    tr = Trainer(args.name, args.train_args, args.port)
    if not args.no_launch:
        tr.start()
        threading.Thread(target=tr.watch, daemon=True).start()
    Handler.trainer = tr
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    srv.daemon_threads = True
    print(f"[server] listening http://127.0.0.1:{args.port} name={args.name}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
