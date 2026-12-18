"""Parallel ranged downloader (resumable per-chunk). usage: pdl.py URL OUT [--workers N] ; HF_TOKEN from env."""
import os, sys, threading, urllib.request, time
url, out = sys.argv[1], sys.argv[2]; W = int(sys.argv[sys.argv.index("--workers")+1]) if "--workers" in sys.argv else 16
CH = 32 * 1024 * 1024
hdr = {"Authorization": f"Bearer {os.environ['HF_TOKEN']}"} if os.environ.get("HF_TOKEN") and "huggingface" in url else {}
class NoRedir(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k): return None
def resolve(u):  # follow redirects manually so the auth header isn't sent to the CDN
    for _ in range(5):
        req = urllib.request.Request(u, headers={**hdr, "Range": "bytes=0-0"} if u.startswith("https://huggingface.co") else {"Range": "bytes=0-0"})
        try:
            r = urllib.request.build_opener(NoRedir).open(req); return u, int(r.headers["Content-Range"].split("/")[1])
        except urllib.error.HTTPError as e:
            if e.code in (301,302,303,307,308): u = e.headers["Location"]; continue
            raise
    raise RuntimeError("too many redirects")
final, size = resolve(url)
print("size", size, flush=True)
os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
if not os.path.exists(out) or os.path.getsize(out) != size:
    with open(out, "ab") as f: f.truncate(size)
chunks = [(i, min(i + CH, size) - 1) for i in range(0, size, CH)]
statef = out + ".done"; done = set(open(statef).read().split()) if os.path.exists(statef) else set()
lock = threading.Lock(); todo = [c for c in chunks if str(c[0]) not in done]; got = [sum(min(c[0]+CH,size)-c[0] for c in chunks if str(c[0]) in done)]
def work():
    global final
    while True:
        with lock:
            if not todo: return
            a, b = todo.pop()
        for attempt in range(8):
            try:
                req = urllib.request.Request(final, headers={"Range": f"bytes={a}-{b}"})
                data = urllib.request.urlopen(req, timeout=60).read()
                if len(data) != b - a + 1: raise IOError("short")
                with lock:
                    with open(out, "r+b") as f: f.seek(a); f.write(data)
                    open(statef, "a").write(f"{a}\n"); got[0] += len(data)
                break
            except Exception as e:
                time.sleep(2 + attempt)
ts = [threading.Thread(target=work) for _ in range(W)]
t0 = time.time(); [t.start() for t in ts]
while any(t.is_alive() for t in ts):
    time.sleep(10); print(f"{got[0]/1e6:.0f}/{size/1e6:.0f} MB  {got[0]/1e6/(time.time()-t0+1e-9):.1f} MB/s(avg this run)", flush=True)
assert os.path.getsize(out) == size and len(todo) == 0, "incomplete — rerun to resume"
print("done")
