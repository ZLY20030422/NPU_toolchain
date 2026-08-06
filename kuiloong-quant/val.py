#!/usr/bin/env python3
"""
inference_quant.py
快速对接 Run.py 生成的 quant.onnx 进行推理示例。
- 默认使用 CIFAR-10 单张图片做演示，用户需替换为自己的数据预/后处理。
"""

import argparse
import os
from pathlib import Path

import numpy as np
import cv2
import onnxruntime as ort
from PIL import Image

# ---------- 用户可修改区域 ----------
# 1. 模型路径：与 Run.py 生成的 quant.onnx 保持一致
DEFAULT_MODEL = "./workspace/quant.onnx"

# 2. 输入节点名：可用 `onnxruntime.tools.symbolic_shape_infer --input_model xxx.onnx`
#    或 Netron 查看，常用为 "input0"、"input" 等
INPUT_NAME = "input0"

# 3. 输入形状（HWC→CHW 后），需与 quant.onnx 固定 shape 对齐
INPUT_SHAPE = (1, 3, 32, 32)   # (batch, C, H, W)

# 4. 类别名（仅示例，CIFAR-10）
CLASS_NAMES = [
    "airplane","automobile","bird","cat","deer",
    "dog","frog","horse","ship","truck"
]

# ---------- 预处理 ----------
def preprocess_cifar(img_path: str) -> np.ndarray:
    """
    CIFAR-10 单张图片预处理示例：
      - 读图 → resize → 归一化 → HWC→CHW → float32
    用户请替换为自己的逻辑。
    """
    img = Image.open(img_path).convert("RGB")
    img = img.resize((INPUT_SHAPE[-2], INPUT_SHAPE[-1]))  # (32,32)
    img = np.asarray(img, dtype=np.float32) / 255.0     # 0-1
    img = (img - np.array([0.4914, 0.4822, 0.4465])) / np.array([0.2023, 0.1994, 0.2010])
    img = np.transpose(img, (2, 0, 1))                  # HWC → CHW
    return np.expand_dims(img, 0)                       # 加 batch

# ---------- 后处理 ----------
def postprocess_cifar(logits: np.ndarray) -> int:
    """
    将模型原始输出 logits → 类别索引
    用户请替换为自己的后处理（如 sigmoid、阈值、NMS 等）。
    """
    probs = softmax(logits[0])         # logits shape: (1, num_classes)
    cls_id = int(np.argmax(probs))
    return cls_id, probs[cls_id]

def softmax(x):
    """数值稳定 softmax"""
    x = x - np.max(x)
    exp = np.exp(x)
    return exp / np.sum(exp)

# ---------- 推理 ----------
class QuantInfer:
    def __init__(self, model_path: str):
        self.sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        self.input_name = self.sess.get_inputs()[0].name
        # 打印输入/输出信息，方便调试
        print(f"[INFO] Model inputs : {[i.name for i in self.sess.get_inputs()]}")
        print(f"[INFO] Model outputs: {[o.name for o in self.sess.get_outputs()]}")

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self.sess.run(None, {self.input_name: x})[0]

# ---------- 主函数 ----------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL, help="quant.onnx 路径")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--single", metavar="IMG", help="单张图片")
    group.add_argument("--folder", metavar="DIR", help="文件夹批量推理")
    args = parser.parse_args()

    infer = QuantInfer(args.model)

    # 单张
    if args.single:
        x = preprocess_cifar(args.single)
        logits = infer(x)
        cls, conf = postprocess_cifar(logits)
        print(f"Predict: {CLASS_NAMES[cls]}  confidence={conf:.4f}")

    # 批量
    elif args.folder:
        folder = Path(args.folder)
        correct, total = 0, 0
        for img_path in folder.glob("*"):
            if not img_path.suffix.lower() in {".png", ".jpg", ".jpeg"}:
                continue
            x = preprocess_cifar(str(img_path))
            logits = infer(x)
            cls, conf = postprocess_cifar(logits)

            # 假设文件名包含真实标签，例如 "cat_123.png"
            true_label = img_path.stem.split("_")[0] if "_" in img_path.stem else "unknown"
            if true_label in CLASS_NAMES:
                total += 1
                correct += (CLASS_NAMES[cls] == true_label)
            print(f"{img_path.name} -> {CLASS_NAMES[cls]} ({conf:.2f})")

        if total:
            print(f"Acc: {correct}/{total} = {100*correct/total:.2f}%")

if __name__ == "__main__":
    main()