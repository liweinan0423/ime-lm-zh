# ime-lm-zh

自训练小模型中文输入法语言模型:29.4M 参数字级 Transformer,用于拼音输入法候选重排序。

## 模型

- 架构:8 层 Transformer,d_model=512,GQA(8Q/4KV),RoPE,RMSNorm,SwiGLU,词表 8192 字,tied embedding
- 预训练:中文维基百科 + 知乎回答,约 11.8 亿字,130000 步(batch 64,上下文 256),val_loss 2.599
- 继续预训练:LCCC-large 日常对话语料(1200 万组对话,4.1 亿字)+ 35% 旧语料回放防遗忘,40000 步
- 量化:权重分组 int8(block=128,激活 fp32),134MB -> 约 38MB,评测零掉分
- 评测:40 组候选重排题(同音消歧/语义搭配/常识/口语),正式版 38/40,聊天版 37/40(口语题分数差距显著拉开)

## 流水线

```powershell
python download_data.py          # 下载维基+知乎语料
python prepare_data.py --parquet data/wiki-*.parquet data/zhihu-*.parquet --out data/processed --vocab-size 8192
python train.py --data data/processed --preset formal --steps 130000 --batch 64 --lr 6e-4 --eval-every 1000 --out ckpt-formal

python download_chat.py          # 下载 LCCC 聊天语料
python prepare_chat.py ckpt-formal/ckpt.pt
python train.py --data data/chat --preset formal --steps 40000 --batch 64 --lr 2e-4 --eval-every 1000 --out ckpt-chat --continue-from ckpt-formal/ckpt.pt

python eval.py ckpt-chat/ckpt.pt
python export_onnx.py ckpt-chat/ckpt.pt
python export_variants.py        # 生成 ime-lm-w8.onnx
python eval_onnx.py ime-lm-w8.onnx ckpt-chat/ckpt.pt
```

## 说明

- 模型文件(ckpt / onnx)不入仓库,体积过大;用上面的流水线可复现。
- LCCC 语料为研究用途,公开发布前需核查授权。
- 下一步:接入 Trime(安卓 Rime)做候选重排,KV cache 增量打分。
