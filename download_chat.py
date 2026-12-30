"""Download LCCC-large chat corpus (resumable)."""
import os, urllib.request

URL = "https://huggingface.co/datasets/silver/lccc/resolve/main/lccc_large.jsonl.gz"
OUT = "data/lccc_large.jsonl.gz"
os.makedirs("data", exist_ok=True)
done = os.path.getsize(OUT) if os.path.exists(OUT) else 0
req = urllib.request.Request(URL, headers={"Range": f"bytes={done}-"} if done else {})
with urllib.request.urlopen(req) as r:
    total = done + int(r.headers.get("Content-Length", 0))
    mode = "ab" if done and r.status == 206 else "wb"
    if mode == "wb": done = 0
    with open(OUT, mode) as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk: break
            f.write(chunk); done += len(chunk)
            print(f"\r{done/1e6:.0f}/{total/1e6:.0f} MB", end="", flush=True)
print("\ndone", OUT, round(os.path.getsize(OUT)/1e6), "MB")
