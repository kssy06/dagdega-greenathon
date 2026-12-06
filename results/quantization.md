# Accuracy kept after quantization (test set, mAP50-95)

| Precision | mAP50-95 | loss vs FP32 (points) | model size (MB) |
|---|---|---|---|
| pt_fp32 | 0.5853 | +0.00 | 5.44 |
| pt_fp16 | 0.5833 | +0.20 |  |
| onnx_fp32 | 0.5855 | -0.02 | 9.86 |
| onnx_int8 | 0.4432 | +14.21 | 3.04 |

Params: 2.54 M — GFLOPs@640: 6.06 — MACs: 3.03 G
CoreML INT8 weights use the same 8-bit scheme; its accuracy can only be run on macOS/iPhone.
