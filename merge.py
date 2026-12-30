"""Average two checkpoints (model soup). Usage: python merge.py ckpt-formal/ckpt.pt ckpt-chat/ckpt.pt ckpt-merged/ckpt.pt [alpha]"""
import os, sys
import torch

a = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
b = torch.load(sys.argv[2], map_location="cpu", weights_only=False)
alpha = float(sys.argv[4]) if len(sys.argv) > 4 else 0.5   # weight of second ckpt
merged = {k: (1 - alpha) * a["model"][k].float() + alpha * b["model"][k].float() for k in a["model"]}
os.makedirs(os.path.dirname(sys.argv[3]), exist_ok=True)
torch.save({"model": merged, "cfg": a["cfg"], "vocab": a["vocab"], "step": 0, "val_loss": 0.0}, sys.argv[3])
print(f"merged alpha={alpha} -> {sys.argv[3]}")
