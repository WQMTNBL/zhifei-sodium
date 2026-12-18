"""多线程 Range 下载器：hf-mirror 单连接限速，用分块并发提速。"""
import os, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

def head_size(url):
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=30) as r:
        return int(r.headers.get("Content-Length", 0)), r.geturl()

def fetch(url, start, end, part):
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
            if len(data) == end - start + 1:
                with open(part, "wb") as f:
                    f.write(data)
                return len(data)
        except Exception as e:
            if attempt == 3:
                raise
            time.sleep(1 + attempt)
    raise RuntimeError(f"chunk {start}-{end} failed")

def download(url, out, threads=8, chunk_mb=2):
    size, final_url = head_size(url)
    print(f"[dl] {out} size={size/1e6:.1f}MB threads={threads}", flush=True)
    if os.path.exists(out) and os.path.getsize(out) == size:
        print("[dl] already complete", flush=True); return
    os.makedirs(os.path.dirname(out), exist_ok=True)
    chunk = chunk_mb * 1024 * 1024
    jobs = []
    for i, s in enumerate(range(0, size, chunk)):
        jobs.append((s, min(s + chunk - 1, size - 1), out + f".part{i:04d}"))
    t0 = time.time()
    with ThreadPoolExecutor(threads) as ex:
        futs = [ex.submit(fetch, final_url, s, e, p) for s, e, p in jobs]
        done = 0
        for f in futs:
            f.result(); done += 1
            if done % 4 == 0:
                print(f"  {done}/{len(jobs)} chunks {time.time()-t0:.0f}s", flush=True)
    with open(out, "wb") as w:
        for _, _, p in jobs:
            with open(p, "rb") as r: w.write(r.read())
            os.remove(p)
    dt = time.time() - t0
    print(f"[dl] done {size/1e6:.1f}MB in {dt:.1f}s ({size/dt/1e6:.2f}MB/s)", flush=True)

if __name__ == "__main__":
    url, out = sys.argv[1], sys.argv[2]
    threads = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    download(url, out, threads)
