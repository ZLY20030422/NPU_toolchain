#!/usr/bin/env python3
"""
检查PyTorch .pth文件是否包含模型结构描述的脚本

用法:
    python check_pth.py <pth_file_path>
"""

import torch
import argparse
import sys
from pathlib import Path


def infer_architecture(state_dict):
    """
    从state_dict推断网络架构信息
    
    Args:
        state_dict: 模型的state_dict
        
    Returns:
        dict: 推断的架构信息
    """
    arch_info = {
        'layers': [],
        'has_transformer': False,
        'has_embedding': False,
        'has_fc': False,
    }
    
    keys = list(state_dict.keys())
    
    # 检测常见层类型
    for key in keys:
        if 'transformer' in key.lower():
            arch_info['has_transformer'] = True
        if 'embedding' in key.lower():
            arch_info['has_embedding'] = True
        if 'fc' in key.lower() or key.startswith('linear'):
            arch_info['has_fc'] = True
    
    # 统计参数形状
    arch_info['total_parameters'] = sum(p.numel() for p in state_dict.values())
    
    return arch_info


def check_pth_structure(pth_path):
    """
    检查.pth文件是否包含模型结构
    
    Args:
        pth_path: .pth文件路径
        
    Returns:
        dict: 包含检查结果的字典
    """
    result = {
        'file_path': str(pth_path),
        'file_exists': False,
        'loadable': False,
        'has_model_structure': False,
        'content_type': 'unknown',
        'details': {}
    }
    
    # 检查文件是否存在
    if not Path(pth_path).exists():
        result['error'] = f"文件不存在: {pth_path}"
        return result
    
    result['file_exists'] = True
    result['file_size'] = Path(pth_path).stat().st_size
    
    try:
        # 尝试加载文件
        # PyTorch 2.6+默认weights_only=True，对于完整模型需要设为False
        try:
            checkpoint = torch.load(pth_path, map_location='cpu', weights_only=False)
        except TypeError:
            # 旧版本PyTorch不支持weights_only参数
            checkpoint = torch.load(pth_path, map_location='cpu')
        except (AttributeError, ModuleNotFoundError) as e:
            # 如果是因为缺少模型类定义导致的错误，尝试只加载权重
            try:
                checkpoint = torch.load(pth_path, map_location='cpu', weights_only=True)
                result['loadable'] = True
                result['content_type'] = 'complete_model_without_class'
                result['has_model_structure'] = True
                result['details']['info'] = "包含完整模型但缺少类定义，可能需要导入原始模型类"
                result['details']['error'] = str(e)
                return result
            except:
                raise
        result['loadable'] = True
        
        # 检查加载的内容类型
        if isinstance(checkpoint, torch.nn.Module):
            # 情况1: 保存的是完整模型（包含结构和参数）
            result['has_model_structure'] = True
            result['content_type'] = 'complete_model'
            result['details']['model_class'] = type(checkpoint).__name__
            result['details']['model_type'] = str(type(checkpoint))
            
            # 获取模型参数信息
            try:
                total_params = sum(p.numel() for p in checkpoint.parameters())
                trainable_params = sum(p.numel() for p in checkpoint.parameters() if p.requires_grad)
                result['details']['total_parameters'] = total_params
                result['details']['trainable_parameters'] = trainable_params
            except Exception as e:
                result['details']['parameter_error'] = str(e)
            
            # 尝试获取模型结构
            try:
                result['details']['model_structure'] = str(checkpoint)
            except:
                result['details']['model_structure'] = "无法获取模型结构字符串"
                
        elif isinstance(checkpoint, dict):
            # 情况2: 保存的是字典（可能是state_dict或包含多个部分的字典）
            result['content_type'] = 'dictionary'
            result['details']['dict_keys'] = list(checkpoint.keys())
            
            # 检查常见的保存格式
            if 'init_params' in checkpoint and 'state_dict' in checkpoint:
                # 特殊格式：包含初始化参数和state_dict
                result['content_type'] = 'init_params_with_state_dict'
                result['has_model_structure'] = False  # 技术上没有完整的类定义
                result['can_reconstruct'] = True  # 但可以重建！
                result['details']['init_params'] = checkpoint['init_params']
                result['details']['state_dict_keys_count'] = len(checkpoint['state_dict'])
                result['details']['state_dict_sample_keys'] = list(checkpoint['state_dict'].keys())[:5]
                result['details']['info'] = "包含init_params和state_dict，可以重建模型"
                
                # 分析网络结构
                result['details']['inferred_architecture'] = infer_architecture(checkpoint['state_dict'])
                
            elif 'model_state_dict' in checkpoint:
                result['content_type'] = 'checkpoint_with_state_dict'
                result['has_model_structure'] = False
                result['details']['info'] = "包含model_state_dict，但不包含模型结构"
                
                # 检查是否有其他信息
                if 'optimizer_state_dict' in checkpoint:
                    result['details']['has_optimizer'] = True
                if 'epoch' in checkpoint:
                    result['details']['epoch'] = checkpoint['epoch']
                if 'loss' in checkpoint:
                    result['details']['loss'] = checkpoint['loss']
                    
            elif all(isinstance(k, str) and ('weight' in k or 'bias' in k or 'running' in k or 'num_batches' in k) 
                     for k in list(checkpoint.keys())[:10]):
                # 看起来像是纯state_dict
                result['content_type'] = 'state_dict_only'
                result['has_model_structure'] = False
                result['details']['info'] = "仅包含state_dict（模型参数），不包含模型结构"
                result['details']['num_parameters'] = len(checkpoint)
                result['details']['sample_keys'] = list(checkpoint.keys())[:5]
            else:
                result['has_model_structure'] = False
                result['details']['info'] = "字典类型，但格式不明确"
                
        elif isinstance(checkpoint, (list, tuple)):
            result['content_type'] = 'list_or_tuple'
            result['has_model_structure'] = False
            result['details']['length'] = len(checkpoint)
            result['details']['info'] = "列表或元组类型，通常不包含模型结构"
            
        else:
            result['content_type'] = str(type(checkpoint))
            result['details']['info'] = "未知的保存格式"
            
    except Exception as e:
        result['loadable'] = False
        result['error'] = str(e)
        result['details']['exception_type'] = type(e).__name__
    
    return result


def generate_reconstruction_code(result):
    """
    生成重建模型的示例代码
    
    Args:
        result: check_pth_structure返回的结果字典
    """
    if 'init_params' not in result['details']:
        return
    
    init_params = result['details']['init_params']
    
    print("""
# 步骤1: 定义模型类（根据参数结构推断）
import torch
import torch.nn as nn

class ReconstructedModel(nn.Module):
    def __init__(self, n_state, n_action, n_hidden):
        super().__init__()
        # 根据state_dict的键名定义网络层
        # 这里需要根据实际的state_dict结构来定义
        # 常见层包括: embedding, transformer_encoder, fc等
        pass
    
    def forward(self, x):
        # 实现前向传播
        pass

# 步骤2: 加载checkpoint
checkpoint = torch.load('%s', map_location='cpu')

# 步骤3: 使用init_params创建模型实例
init_params = checkpoint['init_params']
model = ReconstructedModel(**init_params)
# init_params = %s

# 步骤4: 加载state_dict
model.load_state_dict(checkpoint['state_dict'])
model.eval()

print("模型重建成功！")
print(f"模型参数: {init_params}")
""" % (result['file_path'], init_params))


def print_result(result):
    """
    打印检查结果
    
    Args:
        result: check_pth_structure返回的结果字典
    """
    print("=" * 80)
    print("PTH文件检查结果")
    print("=" * 80)
    print(f"文件路径: {result['file_path']}")
    print(f"文件存在: {'是' if result['file_exists'] else '否'}")
    
    if 'file_size' in result:
        file_size_mb = result['file_size'] / (1024 * 1024)
        print(f"文件大小: {file_size_mb:.2f} MB")
    
    print(f"可加载: {'是' if result['loadable'] else '否'}")
    
    if 'error' in result:
        print(f"错误: {result['error']}")
        return
    
    print(f"内容类型: {result['content_type']}")
    print(f"包含模型结构: {'是' if result['has_model_structure'] else '否'}")
    
    if result['has_model_structure']:
        print("\n✓ 此文件包含完整的模型结构和参数")
        print("  可以直接使用 torch.load() 加载并使用模型")
    elif result.get('can_reconstruct'):
        print("\n✓ 此文件包含init_params和state_dict，可以重建模型！")
        print("  虽然没有保存模型类定义，但可以使用init_params重建模型对象")
        print("  然后使用 model.load_state_dict() 加载参数")
    else:
        print("\n✗ 此文件不包含模型结构")
        print("  需要先定义模型类，然后使用 model.load_state_dict() 加载参数")
    
    if result['details']:
        print("\n详细信息:")
        print("-" * 80)
        for key, value in result['details'].items():
            if key == 'model_structure':
                print(f"  {key}:")
                # 只打印前500个字符
                structure_str = str(value)
                if len(structure_str) > 500:
                    print(f"    {structure_str[:500]}...")
                else:
                    print(f"    {structure_str}")
            elif key in ['sample_keys', 'state_dict_sample_keys']:
                print(f"  {key}: {value}")
                if len(value) > 0:
                    print("    ...")
            else:
                print(f"  {key}: {value}")
    
    print("=" * 80)
    
    # 如果可以重建，提供代码示例
    if result.get('can_reconstruct'):
        print("\n" + "=" * 80)
        print("重建模型示例代码:")
        print("=" * 80)
        generate_reconstruction_code(result)


def main():
    parser = argparse.ArgumentParser(
        description='检查PyTorch .pth文件是否包含模型结构描述',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
    python check_pth.py model.pth
    python check_pth.py /path/to/model.pth
    
说明:
    - 完整模型: 使用 torch.save(model, 'model.pth') 保存
      包含模型结构和参数，可以直接加载使用
      
    - 仅参数: 使用 torch.save(model.state_dict(), 'model.pth') 保存
      仅包含参数，需要先定义模型结构才能加载
        """
    )
    parser.add_argument('pth_file', help='.pth文件路径')
    parser.add_argument('-v', '--verbose', action='store_true', 
                       help='显示详细信息')
    
    args = parser.parse_args()
    
    # 检查文件
    result = check_pth_structure(args.pth_file)
    
    # 打印结果
    print_result(result)
    
    # 返回状态码
    if result['has_model_structure']:
        return 0
    else:
        return 1


if __name__ == '__main__':
    sys.exit(main())
