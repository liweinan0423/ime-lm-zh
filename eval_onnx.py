"""用 ONNX 模型跑 40 组评测, 验证量化掉分。用法: python eval_onnx.py ime-lm-int8.onnx ckpt-formal/ckpt.pt"""
import re, sys
import numpy as np, onnxruntime as ort, torch
import ast
_src = open("eval.py", encoding="utf-8").read()
QUESTIONS = ast.literal_eval(re.search(r"QUESTIONS = (\[.*?\])\n", _src, re.S).group(1))

ck = torch.load(sys.argv[2], map_location="cpu", weights_only=False)
stoi = {c: i for i, c in enumerate(ck["vocab"])}
sess = ort.InferenceSession(sys.argv[1], providers=["CPUExecutionProvider"])

def cand_score(ctx, cand):
    ids = [stoi.get(c, 3) for c in ctx + cand]
    logits = sess.run(None, {"ids": np.array([ids], dtype=np.int64)})[0][0]
    lp = logits - np.log(np.exp(logits - logits.max(-1, keepdims=True)).sum(-1, keepdims=True)) - logits.max(-1, keepdims=True)
    s = len(ctx)
    return sum(lp[s + i - 1, ids[s + i]] for i in range(len(cand))) / len(cand)

correct = 0
for i, (ctx, cands) in enumerate(QUESTIONS, 1):
    scored = sorted(((cand_score(ctx, c), c) for c in cands), reverse=True)
    ok = scored[0][1] == cands[0]; correct += ok
    if not ok:
        print(f"MISS {i}. {ctx} -> " + " | ".join(f"{c} {s:.2f}" for s, c in scored))
print(f"RESULT {correct}/{len(QUESTIONS)} correct-first  ({sys.argv[1]})")
