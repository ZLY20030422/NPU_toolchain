#!/usr/bin/env python3
"""
修复后的模型转换脚本 - 支持多种PyTorch模型格式

这个脚本可以处理：
1. 完整模型（需要导入模型类）
2. init_params格式（自动重建）
3. state_dict格式（需要手动定义模型）

用法示例：
    python convert_pytorch_to_onnx.py actor_model.pth -o output.onnx
"""

import sys
import os
import torch
import torch.nn as nn
import argparse
from pathlib import Path

# 尝试导入模型定义（如果存在）
try:
    # 添加模型路径到系统路径
    models_src_path = Path(__file__).parent.parent.parent / 'models' / 'src'
    if models_src_path.exists():
        sys.path.insert(0, str(models_src_path))
        from models import ActorModel
        print("✓ 已导入ActorModel定义")
except ImportError as e:
    print(f"警告: 无法导入模型定义: {e}")
    ActorModel = None


def load_pytorch_model(model_path):
    """
    智能加载PyTorch模型，支持多种格式
    
    Args:
        model_path: 模型文件路径
        
    Returns:
        (model, input_shape): 模型对象和推荐的输入形状
    """
    print(f"正在加载: {model_path}")
    
    # 方法1: 尝试加载完整模型
    try:
        model = torch.load(model_path, map_location='cpu', weights_only=False)
        if isinstance(model, nn.Module):
            print("✓ 成功加载完整模型")
            model.eval()
            
            # 推断输入形状
            input_shape = infer_input_shape(model)
            return model, input_shape
    except Exception as e:
        print(f"加载完整模型失败: {e}")
    
    # 方法2: 尝试加载checkpoint（包含init_params）
    try:
        checkpoint = torch.load(model_path, map_location='cpu', weights_only=True)
    except TypeError:
        checkpoint = torch.load(model_path, map_location='cpu')
    
    if isinstance(checkpoint, dict):
        # 检查init_params格式
        if 'init_params' in checkpoint and 'state_dict' in checkpoint:
            print("检测到init_params格式，正在重建模型...")
            
            init_params = checkpoint['init_params']
            print(f"初始化参数: {init_params}")
            
            # 使用ActorModel重建
            if ActorModel is not None:
                model = ActorModel(**init_params)
                model.load_state_dict(checkpoint['state_dict'])
                model.eval()
                print("✓ 模型重建成功")
                
                input_shape = infer_input_shape(model)
                return model, input_shape
            else:
                raise RuntimeError("无法重建模型：ActorModel类未定义")
        
        # 检查model_state_dict格式
        elif 'model_state_dict' in checkpoint:
            raise RuntimeError(
                "检测到checkpoint格式，但缺少模型结构信息。\n"
                "请先定义模型类，然后使用 model.load_state_dict() 加载。"
            )
        
        # 可能是纯state_dict
        else:
            raise RuntimeError(
                "检测到state_dict格式，但缺少模型结构信息。\n"
                "请先定义模型类，然后使用 model.load_state_dict() 加载。"
            )
    
    raise RuntimeError("无法识别的模型格式")


def infer_input_shape(model):
    """
    推断模型的输入形状
    
    Args:
        model: PyTorch模型
        
    Returns:
        tuple: 输入形状
    """
    # 检查ActorModel的特定属性
    if hasattr(model, 'seq_len') and hasattr(model, 'feature_dim'):
        # Transformer序列输入
        return (model.seq_len, 1, model.feature_dim)
    
    # 检查第一层
    first_layer = None
    for module in model.modules():
        if isinstance(module, (nn.Linear, nn.Conv2d)):
            first_layer = module
            break
    
    if first_layer is not None:
        if isinstance(first_layer, nn.Linear):
            in_features = first_layer.in_features
            return (1, in_features)
        elif isinstance(first_layer, nn.Conv2d):
            in_channels = first_layer.in_channels
            # 假设28x28输入（可以调整）
            return (1, in_channels, 28, 28)
    
    # 默认形状
    print("警告: 无法推断输入形状，使用默认值")
    return (1, 1, 28, 28)


def convert_pytorch_to_onnx(model, output_path, input_shape, opset_version=11):
    """
    将PyTorch模型转换为ONNX格式
    
    Args:
        model: PyTorch模型
        output_path: 输出ONNX文件路径
        input_shape: 输入张量形状
        opset_version: ONNX opset版本
    """
    print(f"\n开始转换为ONNX...")
    print(f"输入形状: {input_shape}")
    print(f"输出路径: {output_path}")
    
    # 创建虚拟输入
    dummy_input = torch.randn(*input_shape)
    
    # 确定动态轴
    if len(input_shape) == 3:
        # [seq_len, batch, features]
        dynamic_axes = {
            'input': {1: 'batch_size'},
            'output': {1: 'batch_size'}
        }
    elif len(input_shape) == 2:
        # [batch, features]
        dynamic_axes = {
            'input': {0: 'batch_size'},
            'output': {0: 'batch_size'}
        }
    else:
        # [batch, channels, height, width]
        dynamic_axes = {
            'input': {0: 'batch_size'},
            'output': {0: 'batch_size'}
        }
    
    # 导出
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes=dynamic_axes,
        verbose=False
    )
    
    print("✓ ONNX转换成功")
    
    # 验证
    try:
        import onnx
        onnx_model = onnx.load(output_path)
        onnx.checker.check_model(onnx_model)
        print("✓ ONNX模型验证通过")
    except ImportError:
        print("提示: 安装onnx包可以验证导出的模型")
    except Exception as e:
        print(f"警告: ONNX验证失败: {e}")


def main():
    parser = argparse.ArgumentParser(
        description='将PyTorch模型转换为ONNX格式（支持多种格式）'
    )
    parser.add_argument('model', help='输入PyTorch模型文件 (.pt/.pth)')
    parser.add_argument('-o', '--output', required=True, help='输出ONNX文件路径')
    parser.add_argument('--input-shape', nargs='+', type=int,
                       help='手动指定输入形状，例如: 4 1 13')
    parser.add_argument('--opset', type=int, default=14,
                       help='ONNX opset版本 (默认: 14, 推荐13+)')
    
    args = parser.parse_args()
    
    try:
        # 加载模型
        model, auto_input_shape = load_pytorch_model(args.model)
        
        # 确定输入形状
        if args.input_shape:
            input_shape = tuple(args.input_shape)
            print(f"使用手动指定的输入形状: {input_shape}")
        else:
            input_shape = auto_input_shape
            print(f"使用自动推断的输入形状: {input_shape}")
        
        # 创建输出目录
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # 转换
        convert_pytorch_to_onnx(model, args.output, input_shape, args.opset)
        
        # 文件信息
        file_size = output_path.stat().st_size / (1024 * 1024)
        print(f"\n文件大小: {file_size:.2f} MB")
        print(f"保存位置: {args.output}")
        
        return 0
        
    except Exception as e:
        print(f"\n错误: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    sys.exit(main())
