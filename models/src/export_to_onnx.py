#!/usr/bin/env python3
"""
将PyTorch模型导出为ONNX格式

支持两种输入：
1. 包含init_params的.pth文件（自动重建模型）
2. 完整的模型.pth/.pt文件（需要导入模型类）

用法:
    python export_to_onnx.py <pth_file> -o <output.onnx>
"""

import torch
import torch.nn as nn
import argparse
import sys
from pathlib import Path

# 导入模型定义
from models import ActorModel, PositionalEncoding


def load_model_from_pth(pth_path, model_class=None):
    """
    从.pth文件加载模型，支持多种格式
    
    Args:
        pth_path: .pth或.pt文件路径
        model_class: 模型类（如果为None，使用默认的ActorModel）
        
    Returns:
        model: 加载好的模型
    """
    print(f"正在加载: {pth_path}")
    
    try:
        # 尝试直接加载完整模型
        model = torch.load(pth_path, map_location='cpu', weights_only=False)
        if isinstance(model, nn.Module):
            print("✓ 加载完整模型成功")
            model.eval()
            return model
    except:
        pass
    
    # 尝试加载checkpoint格式
    try:
        checkpoint = torch.load(pth_path, map_location='cpu', weights_only=True)
    except TypeError:
        checkpoint = torch.load(pth_path, map_location='cpu')
    
    # 检查是否包含init_params（可重建格式）
    if isinstance(checkpoint, dict) and 'init_params' in checkpoint and 'state_dict' in checkpoint:
        print("检测到init_params格式，正在重建模型...")
        
        init_params = checkpoint['init_params']
        print(f"初始化参数: {init_params}")
        
        if model_class is None:
            model_class = ActorModel
        
        model = model_class(**init_params)
        model.load_state_dict(checkpoint['state_dict'])
        model.eval()
        
        print("✓ 模型重建成功")
        return model
    
    # 其他格式
    raise ValueError(
        "不支持的文件格式。\n"
        "支持的格式：\n"
        "1. 完整模型（torch.save(model, ...)）\n"
        "2. init_params + state_dict 格式"
    )


def export_to_onnx(model, output_path, input_shape=None, opset_version=11, dynamic_axes=None):
    """
    导出模型到ONNX格式
    
    Args:
        model: PyTorch模型
        output_path: 输出ONNX文件路径
        input_shape: 输入张量形状，例如 (4, 1, 13) 或 (1, 52)
        opset_version: ONNX opset版本
        dynamic_axes: 动态轴配置
    """
    model.eval()
    
    # 确定输入形状
    if input_shape is None:
        if hasattr(model, 'seq_len') and hasattr(model, 'feature_dim'):
            # ActorModel默认输入
            input_shape = (model.seq_len, 1, model.feature_dim)
        elif hasattr(model, 'n_state'):
            # 扁平输入
            input_shape = (1, model.n_state)
        else:
            raise ValueError("无法推断输入形状，请使用 --input-shape 参数指定")
    
    print(f"使用输入形状: {input_shape}")
    
    # 创建虚拟输入
    dummy_input = torch.randn(*input_shape)
    
    # 设置动态轴（可选）
    if dynamic_axes is None:
        # 默认batch维度为动态
        if len(input_shape) == 3:
            dynamic_axes = {
                'input': {1: 'batch_size'},  # [seq_len, batch, features]
                'output': {1: 'batch_size'}
            }
        else:
            dynamic_axes = {
                'input': {0: 'batch_size'},  # [batch, features]
                'output': {0: 'batch_size'}
            }
    
    # 导出到ONNX
    print(f"导出到ONNX: {output_path}")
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
    
    print("✓ ONNX导出成功")
    
    # 验证导出的模型
    try:
        import onnx
        onnx_model = onnx.load(output_path)
        onnx.checker.check_model(onnx_model)
        print("✓ ONNX模型验证通过")
        
        # 打印模型信息
        print("\nONNX模型信息:")
        print(f"  IR版本: {onnx_model.ir_version}")
        print(f"  Opset版本: {opset_version}")
        print(f"  输入: {[i.name for i in onnx_model.graph.input]}")
        print(f"  输出: {[o.name for o in onnx_model.graph.output]}")
        
    except ImportError:
        print("警告: 未安装onnx包，跳过验证")
    except Exception as e:
        print(f"警告: ONNX验证失败: {e}")
    
    # 文件大小
    file_size = Path(output_path).stat().st_size / (1024 * 1024)
    print(f"\n文件大小: {file_size:.2f} MB")


def main():
    parser = argparse.ArgumentParser(
        description='将PyTorch模型导出为ONNX格式',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
    # 从init_params格式导出
    python export_to_onnx.py models/actor_model.pth -o actor.onnx
    
    # 从完整模型导出
    python export_to_onnx.py models/actor_model_full.pth -o actor.onnx
    
    # 指定输入形状（序列格式）
    python export_to_onnx.py model.pth -o output.onnx --input-shape 4 1 13
    
    # 指定输入形状（扁平格式）
    python export_to_onnx.py model.pth -o output.onnx --input-shape 1 52
    
    # 指定opset版本
    python export_to_onnx.py model.pth -o output.onnx --opset 13
        """
    )
    parser.add_argument('pth_file', help='输入的.pth或.pt文件')
    parser.add_argument('-o', '--output', required=True, help='输出的.onnx文件路径')
    parser.add_argument('--input-shape', nargs='+', type=int,
                       help='输入张量形状，例如: 4 1 13 或 1 52')
    parser.add_argument('--opset', type=int, default=11,
                       help='ONNX opset版本 (默认: 11)')
    parser.add_argument('--test', action='store_true',
                       help='测试导出的ONNX模型')
    
    args = parser.parse_args()
    
    # 检查输入文件
    if not Path(args.pth_file).exists():
        print(f"错误: 文件不存在: {args.pth_file}", file=sys.stderr)
        return 1
    
    # 创建输出目录
    output_dir = Path(args.output).parent
    if output_dir and not output_dir.exists():
        output_dir.mkdir(parents=True, exist_ok=True)
    
    try:
        # 加载模型
        model = load_model_from_pth(args.pth_file)
        
        # 解析输入形状
        input_shape = None
        if args.input_shape:
            input_shape = tuple(args.input_shape)
        
        # 导出到ONNX
        export_to_onnx(
            model,
            args.output,
            input_shape=input_shape,
            opset_version=args.opset
        )
        
        # 测试ONNX模型
        if args.test:
            print("\n" + "=" * 80)
            print("测试ONNX模型")
            print("=" * 80)
            test_onnx_model(args.output, model, input_shape)
        
        return 0
        
    except Exception as e:
        print(f"错误: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        return 1


def test_onnx_model(onnx_path, pytorch_model, input_shape=None):
    """测试ONNX模型输出是否与PyTorch一致"""
    try:
        import onnxruntime as ort
        import numpy as np
    except ImportError:
        print("警告: 未安装onnxruntime，跳过测试")
        return
    
    # 创建ONNX Runtime会话
    ort_session = ort.InferenceSession(onnx_path)
    
    # 确定输入形状
    if input_shape is None:
        if hasattr(pytorch_model, 'seq_len'):
            input_shape = (pytorch_model.seq_len, 1, pytorch_model.feature_dim)
        else:
            input_shape = (1, pytorch_model.n_state)
    
    # 创建测试输入
    test_input = torch.randn(*input_shape)
    
    # PyTorch推理
    with torch.no_grad():
        pytorch_output = pytorch_model(test_input)
    
    # ONNX推理
    onnx_output = ort_session.run(
        None,
        {'input': test_input.numpy()}
    )[0]
    
    # 比较输出
    pytorch_output_np = pytorch_output.numpy()
    diff = np.abs(pytorch_output_np - onnx_output).max()
    
    print(f"输入形状: {test_input.shape}")
    print(f"PyTorch输出形状: {pytorch_output_np.shape}")
    print(f"ONNX输出形状: {onnx_output.shape}")
    print(f"最大差异: {diff:.6e}")
    
    if diff < 1e-5:
        print("✓ ONNX模型输出与PyTorch一致")
    else:
        print("⚠ ONNX模型输出与PyTorch存在差异")


if __name__ == '__main__':
    sys.exit(main())
