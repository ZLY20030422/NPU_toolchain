#!/usr/bin/env python3
"""
通用的PyTorch模型检查工具 - 可以检查任何.pth文件

用法:
    python check_pth_universal.py <pth_file>
"""

import torch
import argparse
import sys
from pathlib import Path
import pickle


def safe_load(pth_path):
    """
    安全地加载.pth文件，处理各种格式和PyTorch版本
    
    Returns:
        (checkpoint, load_method): 加载的内容和使用的方法
    """
    methods_tried = []
    
    # 方法1: 尝试weights_only=True (仅权重，最安全)
    try:
        checkpoint = torch.load(pth_path, map_location='cpu', weights_only=True)
        return checkpoint, 'weights_only'
    except TypeError:
        # 旧版本PyTorch
        pass
    except Exception as e:
        methods_tried.append(('weights_only=True', str(e)))
    
    # 方法2: 尝试weights_only=False (包含模型类)
    try:
        checkpoint = torch.load(pth_path, map_location='cpu', weights_only=False)
        return checkpoint, 'full_load'
    except TypeError:
        # 旧版本PyTorch不支持weights_only参数
        pass
    except Exception as e:
        methods_tried.append(('weights_only=False', str(e)))
    
    # 方法3: 旧版本PyTorch默认加载
    try:
        checkpoint = torch.load(pth_path, map_location='cpu')
        return checkpoint, 'legacy_load'
    except Exception as e:
        methods_tried.append(('legacy_load', str(e)))
    
    # 所有方法都失败
    raise RuntimeError(f"无法加载文件，尝试了以下方法:\n" + 
                      "\n".join(f"  - {m}: {e}" for m, e in methods_tried))


def analyze_checkpoint(checkpoint, load_method):
    """分析checkpoint的内容"""
    result = {
        'load_method': load_method,
        'type': type(checkpoint).__name__,
        'has_model_structure': False,
        'can_reconstruct': False,
        'details': {}
    }
    
    # 情况1: 完整模型对象
    if isinstance(checkpoint, torch.nn.Module):
        result['has_model_structure'] = True
        result['content_type'] = 'complete_model'
        result['details']['model_class'] = type(checkpoint).__name__
        
        try:
            total_params = sum(p.numel() for p in checkpoint.parameters())
            trainable_params = sum(p.numel() for p in checkpoint.parameters() if p.requires_grad)
            result['details']['total_parameters'] = total_params
            result['details']['trainable_parameters'] = trainable_params
        except:
            pass
            
    # 情况2: 字典格式
    elif isinstance(checkpoint, dict):
        keys = list(checkpoint.keys())
        result['details']['keys'] = keys
        
        # 检查是否包含init_params和state_dict (可重建格式)
        if 'init_params' in checkpoint and 'state_dict' in checkpoint:
            result['content_type'] = 'init_params_with_state_dict'
            result['can_reconstruct'] = True
            result['details']['init_params'] = checkpoint['init_params']
            result['details']['state_dict_keys'] = len(checkpoint['state_dict'])
            
            # 分析网络结构
            state_dict = checkpoint['state_dict']
            result['details']['architecture'] = analyze_architecture(state_dict)
            
        # 标准checkpoint格式
        elif 'model_state_dict' in checkpoint:
            result['content_type'] = 'checkpoint'
            result['details']['has_optimizer'] = 'optimizer_state_dict' in checkpoint
            result['details']['has_epoch'] = 'epoch' in checkpoint
            
        # 纯state_dict
        elif all(isinstance(k, str) for k in keys[:5]):
            result['content_type'] = 'state_dict'
            result['details']['num_params'] = len(checkpoint)
            result['details']['sample_keys'] = keys[:5]
            
        else:
            result['content_type'] = 'unknown_dict'
    
    else:
        result['content_type'] = 'unknown'
    
    return result


def analyze_architecture(state_dict):
    """从state_dict分析网络架构"""
    arch = {
        'total_params': sum(p.numel() for p in state_dict.values()),
        'num_layers': len(state_dict),
        'layer_types': set()
    }
    
    # 检测层类型
    for key in state_dict.keys():
        if 'conv' in key.lower():
            arch['layer_types'].add('conv')
        if 'linear' in key.lower() or 'fc' in key.lower():
            arch['layer_types'].add('linear')
        if 'bn' in key.lower() or 'batch_norm' in key.lower():
            arch['layer_types'].add('batch_norm')
        if 'transformer' in key.lower():
            arch['layer_types'].add('transformer')
        if 'embedding' in key.lower():
            arch['layer_types'].add('embedding')
        if 'lstm' in key.lower() or 'gru' in key.lower():
            arch['layer_types'].add('rnn')
    
    arch['layer_types'] = list(arch['layer_types'])
    return arch


def print_result(file_path, result):
    """打印分析结果"""
    print("=" * 80)
    print("PTH文件分析结果")
    print("=" * 80)
    print(f"文件路径: {file_path}")
    
    file_size = Path(file_path).stat().st_size / (1024 * 1024)
    print(f"文件大小: {file_size:.2f} MB")
    print(f"加载方法: {result['load_method']}")
    print(f"内容类型: {result.get('content_type', result['type'])}")
    print()
    
    # 判断能否使用
    if result['has_model_structure']:
        print("✓ 包含完整模型结构")
        print("  可以直接使用 torch.load(file, weights_only=False) 加载")
        print("  （需要确保模型类定义可访问）")
    elif result['can_reconstruct']:
        print("✓ 包含init_params和state_dict，可以重建模型")
        print("  需要定义匹配的模型类，然后使用init_params初始化")
        print("  再使用model.load_state_dict()加载参数")
    else:
        print("✗ 仅包含模型参数")
        print("  需要先定义模型结构，然后使用model.load_state_dict()加载")
    
    # 打印详细信息
    if result['details']:
        print()
        print("详细信息:")
        print("-" * 80)
        for key, value in result['details'].items():
            if isinstance(value, dict):
                print(f"{key}:")
                for k, v in value.items():
                    print(f"  {k}: {v}")
            elif isinstance(value, list) and len(value) > 10:
                print(f"{key}: {value[:5]} ... (共{len(value)}项)")
            else:
                print(f"{key}: {value}")
    
    print("=" * 80)
    
    # 如果可以重建，提供示例代码
    if result['can_reconstruct']:
        print()
        print("重建示例:")
        print("-" * 80)
        print(f"""
import torch

# 1. 加载checkpoint
checkpoint = torch.load('{file_path}', map_location='cpu')

# 2. 获取初始化参数
init_params = checkpoint['init_params']
print(f"Init params: {{init_params}}")

# 3. 定义并初始化模型
# class YourModel(nn.Module):
#     def __init__(self, **init_params):
#         ...
# model = YourModel(**init_params)

# 4. 加载参数
# model.load_state_dict(checkpoint['state_dict'])
# model.eval()
""")
        print("=" * 80)


def main():
    parser = argparse.ArgumentParser(
        description='分析PyTorch .pth文件内容和结构'
    )
    parser.add_argument('pth_file', help='.pth文件路径')
    
    args = parser.parse_args()
    
    if not Path(args.pth_file).exists():
        print(f"错误: 文件不存在: {args.pth_file}", file=sys.stderr)
        return 1
    
    try:
        # 加载文件
        checkpoint, load_method = safe_load(args.pth_file)
        
        # 分析内容
        result = analyze_checkpoint(checkpoint, load_method)
        
        # 打印结果
        print_result(args.pth_file, result)
        
        return 0
        
    except Exception as e:
        print(f"错误: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    sys.exit(main())
