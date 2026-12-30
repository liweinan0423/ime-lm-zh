"""候选打分测试: 给句子打平均分, 越高越像人话。用法: python score.py ckpt-formal/ckpt.pt"""
import sys, torch, torch.nn.functional as F
from train import LM

ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
vocab = ck["vocab"]; stoi = {c: i for i in range(len(vocab)) for c in [vocab[i]]}
model = LM(ck["cfg"], len(vocab)); model.load_state_dict(ck["model"]); model.eval()
print(f"checkpoint step={ck['step']} val_loss={ck['val_loss']:.3f}")

def score(s):
    ids = torch.tensor([[stoi.get(c, 3) for c in s]])
    with torch.no_grad():
        logits, _ = model(ids)
    lp = F.log_softmax(logits[0, :-1], dim=-1)
    return sum(lp[i, ids[0, i + 1]].item() for i in range(len(s) - 1)) / (len(s) - 1)

tests = ["中国的首都是北京。", "中国的首都是南京。", "中国的首都是香蕉。",
         "今天天气很好，我们去公园玩。", "今天天气很好，我们去公园吃。",
         "我喜欢吃苹果。", "我喜欢吃桌子。",
         "明天上午十点开会，别忘了带电脑。", "明天上午十点开会，别忘了带香蕉。"]
for s in tests:
    print(f"{score(s):.3f}  {s}")

for prompt in ["今天天气", "我喜欢", "中国的首都", "明天我们"]:
    idx = torch.tensor([[stoi.get(c, 3) for c in prompt]])
    out = model.generate(idx, 30)[0].tolist()
    print("SAMPLE", "".join(vocab[i] for i in out))
