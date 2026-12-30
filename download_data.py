"""下载正式版训练语料: 中文维基百科全部6个分片 + 知乎回答2个分片, 共约2.3GB。

v2: 断点续传 (.part + Range) + parquet 完整性校验。旧版中断后留下的
半截文件只要 >10MB 就会被当成完整文件跳过, 然后在处理阶段才报错。
"""
import os, sys, time, urllib.request, urllib.error

FILES = [
    ("wiki-00000.parquet", "https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/20231101.zh/train-00000-of-00006.parquet"),
    ("wiki-00001.parquet", "https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/20231101.zh/train-00001-of-00006.parquet"),
    ("wiki-00002.parquet", "https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/20231101.zh/train-00002-of-00006.parquet"),
    ("wiki-00003.parquet", "https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/20231101.zh/train-00003-of-00006.parquet"),
    ("wiki-00004.parquet", "https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/20231101.zh/train-00004-of-00006.parquet"),
    ("wiki-00005.parquet", "https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/20231101.zh/train-00005-of-00006.parquet"),
    ("zhihu-00000.parquet", "https://huggingface.co/datasets/wangrui6/Zhihu-KOL/resolve/main/data/train-00000-of-00005-a1278ede4e8c5cdb.parquet"),
    ("zhihu-00001.parquet", "https://huggingface.co/datasets/wangrui6/Zhihu-KOL/resolve/main/data/train-00001-of-00005-1fc2da944397e9c2.parquet"),
]


def is_valid_parquet(path):
    """能读出 footer 元数据才算完整; 没装 pyarrow 时退回大小判断。"""
    try:
        import pyarrow.parquet as pq
    except ImportError:
        return os.path.getsize(path) > 10_000_000
    try:
        pf = pq.ParquetFile(path)
        return pf.metadata is not None and pf.metadata.num_rows > 0
    except Exception:
        return False


def download_one(name, url, path):
    part = path + ".part"
    # 旧版留下的半截文件: 校验不过就转成 .part 续传, 不从头下
    if os.path.exists(path):
        if is_valid_parquet(path):
            print("skip (已完整)", name, flush=True)
            return
        print("发现不完整文件, 转为断点续传:", name, flush=True)
        if os.path.exists(part):
            os.remove(part)
        os.replace(path, part)

    for attempt in range(1, 6):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        req = urllib.request.Request(url, headers={"User-Agent": "ime-model-downloader"})
        if have:
            req.add_header("Range", f"bytes={have}-")
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                # 服务器不支持 Range 时会返回 200 全量, 这时必须从头写
                append = have > 0 and resp.status == 206
                if have and not append:
                    have = 0
                total = resp.headers.get("Content-Length")
                total = have + int(total) if total else None
                mode = "ab" if append else "wb"
                done = have
                last_report = done
                with open(part, mode) as f:
                    while True:
                        block = resp.read(1 << 20)
                        if not block:
                            break
                        f.write(block)
                        done += len(block)
                        if done - last_report >= 50_000_000:
                            last_report = done
                            suffix = f"/{total/1e6:.0f}MB" if total else ""
                            print(f"  {name}: {done/1e6:.0f}MB{suffix}", flush=True)
            if total and os.path.getsize(part) != total:
                raise IOError(f"大小不对: {os.path.getsize(part)} != {total}")
            if not is_valid_parquet(part):
                raise IOError("parquet 校验失败, 文件不完整")
            os.replace(part, path)
            print("done", name, round(os.path.getsize(path) / 1e6), "MB", flush=True)
            return
        except Exception as e:
            print(f"  {name} 第{attempt}次尝试失败: {e}", flush=True)
            if attempt == 5:
                raise
            time.sleep(5 * attempt)


def main():
    os.makedirs("data", exist_ok=True)
    for name, url in FILES:
        print("downloading", name, flush=True)
        download_one(name, url, os.path.join("data", name))
    print("全部下载完成")


if __name__ == "__main__":
    sys.exit(main())
