"""把中文维基百科/知乎 parquet 清洗、繁转简、建字表、编码成 uint16 二进制。

v2: 全程流式处理。旧版把全部原文、清洗结果和 token id 列表同时放内存,
正式版语料约 7 亿字时仅 id 列表就可能占 20GB+, 容易在处理阶段 OOM。
本版分批清洗 -> 落盘临时文件 -> 流式编码, 内存占用与语料大小基本无关。
"""
import argparse, collections, hashlib, json, os, re
from multiprocessing import Pool
import numpy as np
import pyarrow.parquet as pq

SPECIALS = ["<pad>", "<bos>", "<eos>", "<unk>"]
KEEP = re.compile(r"[^\u4e00-\u9fff\u3400-\u4dbf，。！？、；：「」『』（）《》〈〉…—·a-zA-Z0-9 ]")
WS = re.compile(r"[ \t]+")
CHUNK_ROWS = 4000


_table = None
def _init():
    # 用 OpenCC 的繁简单字表做 str.translate (C 速度), 跳过词组级转换
    global _table
    import opencc as _oc
    path = os.path.join(os.path.dirname(_oc.__file__), "dictionary", "TSCharacters.txt")
    _table = {}
    for line in open(path, encoding="utf-8"):
        parts = line.rstrip("\n").split("\t")
        if len(parts) == 2 and len(parts[0]) == 1:
            _table[ord(parts[0])] = parts[1].split(" ")[0]

def clean(text):
    text = text.translate(_table)
    lines = []
    for line in text.split("\n"):
        line = WS.sub(" ", line).strip()
        if len(line) < 10:
            continue
        if line.startswith(("参考文献", "外部链接", "参见", "注释")):
            break
        lines.append(line)
    text = "\n".join(lines)
    text = re.sub(r"https?://\S+", "", text)
    return KEEP.sub("", text)


def iter_raw(paths, max_articles):
    seen = 0
    for path in paths:
        pf = pq.ParquetFile(path)
        cols = pf.schema.names
        use = ["text"] if "text" in cols else ["INSTRUCTION", "RESPONSE"]
        for batch in pf.iter_batches(batch_size=2000, columns=use):
            for row in batch.to_pylist():
                if "text" in row:
                    yield row["text"] or ""
                else:  # 知乎问答: 问题+回答都保留
                    yield (row["INSTRUCTION"] or "") + " " + (row["RESPONSE"] or "")
                seen += 1
                if max_articles and seen >= max_articles:
                    return


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--vocab-size", type=int, default=8192)
    ap.add_argument("--max-articles", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    tmp_path = os.path.join(args.out, "cleaned.tmp.txt")

    # 第一遍: 分批清洗, 边写临时文件边统计字频 (清洗后文本不含换行, 一行一篇)
    counter = collections.Counter()
    n_articles = 0
    n_chars = 0
    raw_iter = iter_raw(args.parquet, args.max_articles)
    with Pool(os.cpu_count(), initializer=_init) as pool, \
            open(tmp_path, "w", encoding="utf-8") as tmp:
        while True:
            chunk = []
            for _ in range(CHUNK_ROWS):
                try:
                    chunk.append(next(raw_iter))
                except StopIteration:
                    break
            if not chunk:
                break
            for text in pool.map(clean, chunk, chunksize=200):
                if len(text) < 100:
                    continue
                tmp.write(text + "\n")
                counter.update(text)
                n_articles += 1
                n_chars += len(text)
            print(f"cleaned articles={n_articles} chars={n_chars/1e6:.1f}M", flush=True)
    print(f"articles={n_articles} chars={n_chars/1e6:.1f}M", flush=True)
    if n_articles == 0:
        raise SystemExit("没有可用文章, 检查 parquet 文件是否完整")

    vocab = SPECIALS + [c for c, _ in counter.most_common(args.vocab_size - len(SPECIALS))]
    stoi = {c: i for i, c in enumerate(vocab)}
    covered = sum(n for c, n in counter.items() if c in stoi)
    print(f"vocab={len(vocab)} coverage={covered/sum(counter.values())*100:.3f}%", flush=True)
    with open(os.path.join(args.out, "vocab.json"), "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False)

    # 第二遍: 流式编码, 分块写 train.bin / val.bin
    bos, eos, unk = stoi["<bos>"], stoi["<eos>"], stoi["<unk>"]
    counts = {"train": 0, "val": 0}
    with open(tmp_path, encoding="utf-8") as tmp, \
            open(os.path.join(args.out, "train.bin"), "wb") as f_train, \
            open(os.path.join(args.out, "val.bin"), "wb") as f_val:
        files = {"train": f_train, "val": f_val}
        buffers = {"train": [], "val": []}
        for line in tmp:
            a = line.rstrip("\n")
            if not a:
                continue
            ids = [bos] + [stoi.get(c, unk) for c in a] + [eos]
            h = int(hashlib.md5(a[:64].encode()).hexdigest(), 16) % 100
            name = "val" if h == 0 else "train"
            buffers[name].extend(ids)
            counts[name] += len(ids)
            if len(buffers[name]) >= 4_000_000:
                np.array(buffers[name], dtype=np.uint16).tofile(files[name])
                buffers[name] = []
        for name in ("train", "val"):
            if buffers[name]:
                np.array(buffers[name], dtype=np.uint16).tofile(files[name])
    os.remove(tmp_path)
    for name in ("train", "val"):
        print(name, f"{counts[name]/1e6:.1f}M tokens", flush=True)


if __name__ == "__main__":
    main()
