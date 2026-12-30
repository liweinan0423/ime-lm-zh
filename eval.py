"""40组候选重排评测: 只算候选字的条件概率。用法: python eval.py ckpt-formal/ckpt.pt"""
import sys, torch, torch.nn.functional as F
from train import LM

QUESTIONS = [('我明天去', ['北京', '背景', '背静']), ('这张照片的', ['背景', '北京', '背静']), ('他已经决定', ['接受', '介寿', '借手']), ('请把文件', ['发给我', '法给我', '罚给我']), ('这个问题很', ['复杂', '复查', '负责']), ('我们需要认真', ['负责', '复杂', '复查']), ('他说话的', ['语气', '雨衣', '寓意']), ('外面下雨了，记得带', ['雨衣', '语气', '寓意']), ('这部电影的', ['寓意', '雨衣', '语气']), ('请在表格里填写你的', ['姓名', '性命', '兴名']), ('我喜欢吃', ['苹果', '桌子', '电脑']), ('明天开会别忘了带', ['电脑', '香蕉', '枕头']), ('今天天气很好，我们去公园', ['玩', '吃', '睡']), ('他把书放在', ['桌子', '苹果', '河里']), ('渴了就喝点', ['水', '饭', '纸']), ('饿了就吃点', ['饭', '水', '书']), ('睡觉之前记得关', ['灯', '门', '窗']), ('出门之前记得锁', ['门', '灯', '饭']), ('医生建议他多', ['休息', '学习', '工作']), ('考试之前要认真', ['复习', '休息', '呼吸']), ('中国的首都是', ['北京', '南京', '香蕉']), ('一年有十二个', ['月', '天', '小时']), ('太阳从', ['东方', '西方', '北方']), ('水在零度会', ['结冰', '沸腾', '蒸发']), ('鱼生活在', ['水里', '树上', '天上']), ('鸟会', ['飞', '游', '爬']), ('汽车需要加', ['油', '水', '饭']), ('手机没电了要', ['充电', '充钱', '冲电']), ('你吃饭了', ['吗', '妈', '马']), ('我先去洗个', ['澡', '早', '枣']), ('麻烦你帮我拿一下', ['手机', '手记', '守机']), ('我们约在地铁站', ['见', '建', '剑']), ('这件衣服太', ['贵', '鬼', '柜']), ('他跑得非常', ['快', '块', '筷']), ('请把声音调', ['小', '笑', '消']), ('我今天有点', ['累', '类', '泪']), ('这道菜有点', ['咸', '先', '线']), ('孩子正在', ['学习', '学细', '雪溪']), ('他每天早上六点', ['起床', '骑床', '气窗']), ('晚安，明天', ['见', '建', '剑'])]

ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
vocab = ck["vocab"]; stoi = {c: i for i, c in enumerate(vocab)}
model = LM(ck["cfg"], len(vocab)); model.load_state_dict(ck["model"]); model.eval()
print(f"checkpoint step={ck['step']} val_loss={ck['val_loss']:.3f}")

def cand_score(ctx, cand):
    ids = [stoi.get(c, 3) for c in ctx + cand]
    x = torch.tensor([ids])
    with torch.no_grad():
        logits, _ = model(x)
    lp = F.log_softmax(logits[0], dim=-1)
    start = len(ctx)
    return sum(lp[start + i - 1, ids[start + i]].item() for i in range(len(cand))) / len(cand)

correct = 0
for i, (ctx, cands) in enumerate(QUESTIONS, 1):
    scored = sorted(((cand_score(ctx, c), c) for c in cands), reverse=True)
    ok = scored[0][1] == cands[0]
    correct += ok
    mark = "OK " if ok else "MISS"
    print(f"{mark} {i:2d}. {ctx} -> " + " | ".join(f"{c} {s:.2f}" for s, c in scored))
print(f"\nRESULT {correct}/{len(QUESTIONS)} correct-first")
