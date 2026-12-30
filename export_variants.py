"""生成两种更温和的量化变体。用法: python export_variants.py
先装依赖: pip install onnx-ir"""
import os
from onnxruntime.quantization import quantize_dynamic, QuantType
from onnxruntime.quantization import matmul_nbits_quantizer as q

# A: 权重分组 int8 (只量化权重, 激活保持 fp32, 大模型常用的温和量化)
quant = q.MatMulNBitsQuantizer(model="ime-lm.onnx", bits=8, block_size=128, is_symmetric=True)
quant.process()
quant.model.save_model_to_file("ime-lm-w8.onnx", use_external_data_format=False)
print("ime-lm-w8.onnx", round(os.path.getsize("ime-lm-w8.onnx") / 1e6, 1), "MB")

# B: 动态 int8 但保留输出层 fp32
quantize_dynamic("ime-lm.onnx", "ime-lm-int8-nohead.onnx", weight_type=QuantType.QInt8,
                 per_channel=True, nodes_to_exclude=["/m/MatMul"])
print("ime-lm-int8-nohead.onnx", round(os.path.getsize("ime-lm-int8-nohead.onnx") / 1e6, 1), "MB")
