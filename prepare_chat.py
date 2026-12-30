"""Encode LCCC chat corpus with the EXISTING vocab from ckpt, mix replay from old data.
Usage: python prepare_chat.py ckpt-formal/ckpt.pt"""
import gzip, json, os, random, re, sys
import numpy as np
import torch

ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
vocab = ck["vocab"]; stoi = {c: i for i, c in enumerate(vocab)}
UNK = stoi.get("<unk>", 3)
os.makedirs("data/chat", exist_ok=True)
json.dump(vocab, open("data/chat/vocab.json", "w", encoding="utf-8"), ensure_ascii=False)

rng = random.Random(42)
chat_ids, val_ids, n_dlg, n_chars = [], [], 0, 0
with gzip.open("data/lccc_large.jsonl.gz", "rt", encoding="utf-8") as f:
    for line in f:
        try: dlg = json.loads(line)
        except Exception: continue
        if isinstance(dlg, dict): dlg = dlg.get("dialogue") or dlg.get("conversations") or []
        turns = []
        for t in dlg:
            t = re.sub(r"\s+", "", str(t))          # LCCC is word-segmented with spaces
            t = re.sub(r"\[.*?\]", "", t)
            if 2 <= len(t) <= 120: turns.append(t)
        if not turns: continue
        text = "\n".join(turns) + "\n"
        ids = [stoi.get(c, UNK) for c in text]
        n_dlg += 1; n_chars += len(text)
        (val_ids if n_dlg % 200 == 0 else chat_ids).extend(ids)
print(f"dialogues={n_dlg} chars={n_chars/1e6:.0f}M chat_tokens={len(chat_ids)/1e6:.0f}M")

# replay: sample chunks from previous corpus so the model does not forget
old = np.memmap("data/processed/train.bin", dtype=np.uint16, mode="r")
target = int(len(chat_ids) * 0.55)   # chat:replay ~= 65:35
replay = []
while sum(len(r) for r in replay) < target:
    i = rng.randrange(0, len(old) - 4096)
    replay.append(np.array(old[i:i + 4096]))
replay = np.concatenate(replay)[:target]
print(f"replay_tokens={len(replay)/1e6:.0f}M")

# interleave chat and replay in 64k blocks, shuffled
blocks = [np.array(chat_ids[i:i+65536], dtype=np.uint16) for i in range(0, len(chat_ids), 65536)]
blocks += [replay[i:i+65536] for i in range(0, len(replay), 65536)]
rng.shuffle(blocks)
train = np.concatenate(blocks)
train.tofile("data/chat/train.bin")
np.array(val_ids, dtype=np.uint16).tofile("data/chat/val.bin")
print(f"train_tokens={len(train)/1e6:.0f}M val_tokens={len(val_ids)/1e6:.1f}M -> data/chat/")
