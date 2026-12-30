"""字级 Transformer 语言模型训练（输入法候选重排序用）。

架构: RoPE + RMSNorm + SwiGLU + GQA + tied embedding, pre-norm。
两个预设:
  v0     : d=256, 6层, ~7M 参数, CPU 可跑, 验证管线
  formal : d=512, 8层, ~29M 参数, 目标正式版, 需 GPU (RTX 4080)
用法:
  python train.py --data data/ --preset v0 --steps 2000 --out ckpt-v0
  python train.py --data data/ --preset formal --steps 200000 --out ckpt-formal --batch 64
"""
import argparse, json, math, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PRESETS = {
    "v0":     dict(d_model=256, n_layer=6, n_head=4, n_kv_head=2, d_ff=768,  block=256),
    "formal": dict(d_model=512, n_layer=8, n_head=8, n_kv_head=4, d_ff=1536, block=256),
}


class RMSNorm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * self.w


def rope_cache(seq, head_dim, device):
    inv = 1.0 / (10000 ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(seq, device=device).float()
    freqs = torch.outer(t, inv)
    return freqs.cos(), freqs.sin()


def apply_rope(x, cos, sin):
    # x: (B, H, T, D)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    cos, sin = cos[None, None], sin[None, None]
    out = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return out.flatten(-2)


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d, h, kv = cfg["d_model"], cfg["n_head"], cfg["n_kv_head"]
        self.h, self.kv, self.hd = h, kv, d // h
        self.norm1, self.norm2 = RMSNorm(d), RMSNorm(d)
        self.q = nn.Linear(d, h * self.hd, bias=False)
        self.k = nn.Linear(d, kv * self.hd, bias=False)
        self.v = nn.Linear(d, kv * self.hd, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.gate = nn.Linear(d, cfg["d_ff"], bias=False)
        self.up = nn.Linear(d, cfg["d_ff"], bias=False)
        self.down = nn.Linear(cfg["d_ff"], d, bias=False)

    def forward(self, x, cos, sin):
        B, T, _ = x.shape
        h = self.norm1(x)
        q = self.q(h).view(B, T, self.h, self.hd).transpose(1, 2)
        k = self.k(h).view(B, T, self.kv, self.hd).transpose(1, 2)
        v = self.v(h).view(B, T, self.kv, self.hd).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if self.kv != self.h:
            rep = self.h // self.kv
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        att = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o(att.transpose(1, 2).reshape(B, T, -1))
        h = self.norm2(x)
        x = x + self.down(F.silu(self.gate(h)) * self.up(h))
        return x


class LM(nn.Module):
    def __init__(self, cfg, vocab_size):
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Embedding(vocab_size, cfg["d_model"])
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg["n_layer"])])
        self.norm = RMSNorm(cfg["d_model"])
        self.apply(self._init)

    def _init(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx, targets=None):
        x = self.emb(idx)
        cos, sin = rope_cache(idx.shape[1], self.blocks[0].hd, idx.device)
        for b in self.blocks:
            x = b(x, cos, sin)
        logits = self.norm(x) @ self.emb.weight.T  # tied head
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, n, temperature=0.8, top_k=40):
        for _ in range(n):
            logits, _ = self(idx[:, -self.cfg["block"]:])
            logits = logits[:, -1] / temperature
            if top_k:
                v, _ = torch.topk(logits, top_k)
                logits[logits < v[:, [-1]]] = -float("inf")
            probs = F.softmax(logits, dim=-1)
            idx = torch.cat([idx, torch.multinomial(probs, 1)], dim=1)
        return idx


def get_batch(data, batch, block, device):
    ix = torch.randint(len(data) - block - 1, (batch,))
    x = torch.stack([torch.from_numpy(data[i:i + block].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1:i + block + 1].astype(np.int64)) for i in ix])
    return x.to(device), y.to(device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--preset", choices=PRESETS, default="v0")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--out", required=True)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", default="", help="从检查点续训")
    ap.add_argument("--continue-from", default="", help="继续预训练: 只加载权重, 步数/学习率/优化器重新开始")
    ap.add_argument("--compile", action="store_true", help="torch.compile 加速 (GPU)")
    ap.add_argument("--grad-accum", type=int, default=1)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.preset == "formal" and device == "cpu":
        raise SystemExit("formal 预设需要 CUDA 显卡, 但 torch 没识别到 GPU。"
                         "先按 README 验证 torch.cuda.is_available() 为 True 再跑,"
                         "不要在 CPU 上挂正式版 (会跑几周)。")
    if device == "cpu":
        torch.set_num_threads(os.cpu_count())
    cfg = PRESETS[args.preset]
    vocab = json.load(open(os.path.join(args.data, "vocab.json"), encoding="utf-8"))
    train = np.memmap(os.path.join(args.data, "train.bin"), dtype=np.uint16, mode="r")
    val = np.memmap(os.path.join(args.data, "val.bin"), dtype=np.uint16, mode="r")
    model = LM(cfg, len(vocab)).to(device)
    nparam = sum(p.numel() for p in model.parameters())
    print(f"device={device} preset={args.preset} params={nparam/1e6:.1f}M "
          f"train_tokens={len(train)/1e6:.1f}M val_tokens={len(val)/1e6:.1f}M", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1)
    start_step = 0
    if args.continue_from:
        ck = torch.load(args.continue_from, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        print(f"continue-pretrain from {args.continue_from} (was step={ck['step']})", flush=True)
    if args.resume:
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); start_step = ck["step"]
        if "optimizer" in ck:
            opt.load_state_dict(ck["optimizer"])
        print(f"resumed from {args.resume} step={start_step}", flush=True)
    if args.compile and device == "cuda":
        model = torch.compile(model)
    use_amp = device == "cuda"

    def lr_at(step):
        warm = max(1, args.steps // 50)
        if step < warm:
            return args.lr * step / warm
        t = (step - warm) / max(1, args.steps - warm)
        return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * t)))

    @torch.no_grad()
    def eval_loss():
        model.eval()
        losses = []
        for _ in range(20):
            x, y = get_batch(val, args.batch, cfg["block"], device)
            with torch.autocast(device, dtype=torch.bfloat16, enabled=use_amp):
                _, loss = model(x, y)
            losses.append(loss.item())
        model.train()
        return sum(losses) / len(losses)

    os.makedirs(args.out, exist_ok=True)
    log = open(os.path.join(args.out, "log.txt"), "a" if args.resume else "w")
    t0 = time.time()
    print(f"step 0 val_loss={eval_loss():.3f}", flush=True)
    for step in range(start_step + 1, args.steps + 1):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        opt.zero_grad(set_to_none=True)
        loss_val = 0.0
        for _ in range(args.grad_accum):
            x, y = get_batch(train, args.batch, cfg["block"], device)
            with torch.autocast(device, dtype=torch.bfloat16, enabled=use_amp):
                _, loss = model(x, y)
            (loss / args.grad_accum).backward()
            loss_val += loss.item() / args.grad_accum
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 50 == 0 or step == 1:
            msg = (f"step {step}/{args.steps} loss={loss_val:.3f} "
                   f"tok/s={(step-start_step)*args.batch*args.grad_accum*cfg['block']/(time.time()-t0):.0f} "
                   f"elapsed={time.time()-t0:.0f}s")
            print(msg, flush=True); log.write(msg + "\n"); log.flush()
        if step % args.eval_every == 0 or step == args.steps:
            vl = eval_loss()
            msg = f"step {step} val_loss={vl:.3f} ppl={math.exp(vl):.1f}"
            print(msg, flush=True); log.write(msg + "\n"); log.flush()
            # 原子保存 + 保留上一份: 存到一半断电也不会把唯一的检查点写坏
            ckpt_path = os.path.join(args.out, "ckpt.pt")
            tmp_path = ckpt_path + ".tmp"
            torch.save({"model": (model._orig_mod if hasattr(model, "_orig_mod") else model).state_dict(),
                        "optimizer": opt.state_dict(), "cfg": cfg, "vocab": vocab,
                        "step": step, "val_loss": vl}, tmp_path)
            if os.path.exists(ckpt_path):
                os.replace(ckpt_path, os.path.join(args.out, "ckpt_prev.pt"))
            os.replace(tmp_path, ckpt_path)
    # 采样展示
    stoi = {c: i for i, c in enumerate(vocab)}
    for prompt in ["今天天气", "我喜欢", "中国的首都"]:
        idx = torch.tensor([[stoi.get(c, 3) for c in prompt]], device=device)
        out = model.generate(idx, 30)[0].tolist()
        print("SAMPLE", "".join(vocab[i] for i in out), flush=True)
    print(f"DONE {time.time()-t0:.0f}s ckpt={args.out}/ckpt.pt", flush=True)


if __name__ == "__main__":
    main()
