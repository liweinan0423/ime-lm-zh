"""导出 ONNX + int8 量化 + 延迟测试。用法: python export_onnx.py ckpt-formal/ckpt.pt"""
import os, sys, time
import torch
from train import LM

ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
vocab = ck["vocab"]
model = LM(ck["cfg"], len(vocab)); model.load_state_dict(ck["model"]); model.eval()
print(f"checkpoint step={ck['step']} val_loss={ck['val_loss']:.3f} params={sum(p.numel() for p in model.parameters())/1e6:.1f}M")

class Wrapper(torch.nn.Module):
    def __init__(self, m): super().__init__(); self.m = m
    def forward(self, ids):
        logits, _ = self.m(ids)
        return logits

out = "ime-lm.onnx"
torch.onnx.export(Wrapper(model), torch.randint(0, len(vocab), (1, 16)), out,
                  input_names=["ids"], output_names=["logits"],
                  dynamic_axes={"ids": {0: "batch", 1: "seq"}, "logits": {0: "batch", 1: "seq"}},
                  opset_version=17, dynamo=False)
print(out, round(os.path.getsize(out) / 1e6, 1), "MB")

from onnxruntime.quantization import quantize_dynamic, QuantType
quantize_dynamic(out, "ime-lm-int8.onnx", weight_type=QuantType.QInt8)
print("ime-lm-int8.onnx", round(os.path.getsize("ime-lm-int8.onnx") / 1e6, 1), "MB")

import numpy as np, onnxruntime as ort
for path in [out, "ime-lm-int8.onnx"]:
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    for batch, seq in [(1, 128), (8, 128)]:
        x = np.random.randint(0, len(vocab), (batch, seq)).astype(np.int64)
        sess.run(None, {"ids": x})
        t0 = time.time()
        for _ in range(20):
            sess.run(None, {"ids": x})
        print(f"{path} batch={batch} seq={seq}: {(time.time()-t0)/20*1000:.1f} ms/run")
