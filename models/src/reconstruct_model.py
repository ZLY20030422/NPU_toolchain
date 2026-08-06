#!/usr/bin/env python3
"""
从包含init_params的.pth文件重建PyTorch模型

用法:
    python reconstruct_model.py <pth_file_path>
"""

import torch
import torch.nn as nn
import argparse
import sys
from pathlib import Path


class ActorModel(nn.Module):
    """
    根据actor_model.pth的结构重建的模型
    
    这个模型使用Transformer编码器架构
    
    参数说明:
        n_state: 总状态维度 (时间步 × 特征维度, 例如 52 = 4 × 13)
        n_action: 动作维度
        n_hidden: 隐藏层维度
    """
    def __init__(self, n_state, n_action, n_hidden):
        super().__init__()
        self.n_state = n_state
        self.n_action = n_action
        self.n_hidden = n_hidden
        
        # 计算序列长度和每个时间步的特征数
        # 从参数结构推断: n_state=52, embedding输入=13, 序列长度=4
        # 所以 52 = 4 × 13
        self.seq_len = 4
        self.feature_dim = n_state // self.seq_len  # 13
        
        # 嵌入层：将每个时间步的特征映射到隐藏维度
        self.embedding = nn.Linear(self.feature_dim, n_hidden)
        
        # 位置编码：固定序列长度
        self.pos_encoder = PositionalEncoding(n_hidden, max_len=self.seq_len)
        
        # Transformer编码器
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=n_hidden,
            nhead=4,  # 从参数维度推断 (192/64 = 3头，但实际是4)
            dim_feedforward=128,  # 从linear1.weight推断
            batch_first=False
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=2  # 从参数中有layers.0和layers.1推断
        )
        
        # 输出层
        self.fc_mean = nn.Linear(n_hidden, n_action)
    
    def forward(self, x):
        """
        前向传播
        
        Args:
            x: 输入张量，形状为 [seq_len, batch_size, feature_dim]
               或者 [batch_size, n_state] 会自动reshape
            
        Returns:
            输出动作，形状为 [seq_len, batch_size, n_action]
        """
        # 如果输入是 [batch_size, n_state]，reshape为序列格式
        if x.dim() == 2:
            batch_size = x.size(0)
            x = x.view(batch_size, self.seq_len, self.feature_dim)
            x = x.transpose(0, 1)  # [seq_len, batch_size, feature_dim]
        
        # 嵌入
        x = self.embedding(x)
        
        # 位置编码
        x = self.pos_encoder(x)
        
        # Transformer编码
        x = self.transformer_encoder(x)
        
        # 输出
        output = self.fc_mean(x)
        
        return output


class PositionalEncoding(nn.Module):
    """位置编码模块"""
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        # 创建位置编码缓冲区
        # 注意：实际保存的pe形状是 [max_len, 1, d_model]
        # 但在加载时会被checkpoint的实际形状覆盖
        self.register_buffer('pe', torch.zeros(max_len, 1, d_model))
    
    def forward(self, x):
        """
        Args:
            x: 输入张量 [seq_len, batch_size, d_model]
        """
        # pe的形状: [seq_len, 1, d_model] 或 [max_len, 1, d_model]
        # 会自动广播到 [seq_len, batch_size, d_model]
        x = x + self.pe[:x.size(0), :, :]
        return x


def load_model_from_checkpoint(pth_path, model_class=None):
    """
    从checkpoint文件加载模型
    
    Args:
        pth_path: .pth文件路径
        model_class: 模型类（如果为None，使用默认的ActorModel）
        
    Returns:
        加载好的模型
    """
    print(f"正在加载: {pth_path}")
    
    # 加载checkpoint
    checkpoint = torch.load(pth_path, map_location='cpu')
    
    # 检查文件格式
    if not isinstance(checkpoint, dict):
        raise ValueError(f"不支持的文件格式: {type(checkpoint)}")
    
    if 'init_params' not in checkpoint:
        raise ValueError("文件中没有init_params，无法自动重建模型")
    
    if 'state_dict' not in checkpoint:
        raise ValueError("文件中没有state_dict，无法加载参数")
    
    # 获取初始化参数
    init_params = checkpoint['init_params']
    print(f"初始化参数: {init_params}")
    
    # 创建模型实例
    if model_class is None:
        model_class = ActorModel
    
    model = model_class(**init_params)
    
    # 加载参数
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    
    print("✓ 模型重建成功！")
    
    return model, init_params


def print_model_info(model, init_params):
    """打印模型信息"""
    print("\n" + "=" * 80)
    print("模型信息:")
    print("=" * 80)
    print(f"模型类: {type(model).__name__}")
    print(f"初始化参数: {init_params}")
    
    # 统计参数
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"总参数数: {total_params:,}")
    print(f"可训练参数: {trainable_params:,}")
    
    print("\n模型结构:")
    print("-" * 80)
    print(model)
    print("=" * 80)


def test_model(model, init_params):
    """测试模型前向传播"""
    print("\n" + "=" * 80)
    print("测试模型前向传播:")
    print("=" * 80)
    
    n_state = init_params['n_state']
    seq_len = model.seq_len
    feature_dim = model.feature_dim
    
    # 测试1: 序列格式输入 [seq_len, batch_size, feature_dim]
    batch_size = 2
    test_input1 = torch.randn(seq_len, batch_size, feature_dim)
    
    print(f"测试1 - 序列格式输入:")
    print(f"  输入形状: {test_input1.shape} (seq_len={seq_len}, batch={batch_size}, features={feature_dim})")
    
    with torch.no_grad():
        output1 = model(test_input1)
    
    print(f"  输出形状: {output1.shape}")
    print(f"  输出示例: {output1[0, 0].item():.4f}")
    
    # 测试2: 扁平格式输入 [batch_size, n_state]
    test_input2 = torch.randn(batch_size, n_state)
    
    print(f"\n测试2 - 扁平格式输入:")
    print(f"  输入形状: {test_input2.shape} (batch={batch_size}, n_state={n_state})")
    
    with torch.no_grad():
        output2 = model(test_input2)
    
    print(f"  输出形状: {output2.shape}")
    print(f"  输出示例: {output2[0, 0].item():.4f}")
    
    print("\n✓ 前向传播成功！")
    print("=" * 80)


def save_reconstructed_model(model, save_path):
    """
    保存完整的模型（包含结构）
    
    Args:
        model: 模型对象
        save_path: 保存路径（支持.pth和.pt扩展名）
    """
    # 确保路径是Path对象
    save_path = Path(save_path)
    
    # 支持.pth和.pt扩展名
    if save_path.suffix not in ['.pth', '.pt']:
        print(f"警告: 扩展名 {save_path.suffix} 不常见，建议使用 .pth 或 .pt")
    
    torch.save(model, save_path)
    print(f"\n✓ 完整模型已保存到: {save_path}")
    print("  （包含模型结构，可以直接使用torch.load加载）")
    print("\n⚠ 注意：加载此文件时需要先导入模型类定义：")
    print("  from models.src.models import ActorModel")
    print("  model = torch.load('{}', weights_only=False)".format(save_path))


def main():
    parser = argparse.ArgumentParser(
        description='从包含init_params的.pth文件重建PyTorch模型'
    )
    parser.add_argument('pth_file', help='.pth文件路径')
    parser.add_argument('-t', '--test', action='store_true', 
                       help='测试模型前向传播')
    parser.add_argument('-s', '--save', type=str, 
                       help='保存重建的完整模型到指定路径（支持.pth和.pt）')
    parser.add_argument('--export-onnx', type=str,
                       help='导出为ONNX格式（推荐用于部署）')
    parser.add_argument('-v', '--verbose', action='store_true', 
                       help='显示详细信息')
    
    args = parser.parse_args()
    
    try:
        # 加载模型
        model, init_params = load_model_from_checkpoint(args.pth_file)
        
        # 打印模型信息
        if args.verbose:
            print_model_info(model, init_params)
        else:
            total_params = sum(p.numel() for p in model.parameters())
            print(f"模型参数总数: {total_params:,}")
        
        # 测试模型
        if args.test:
            test_model(model, init_params)
        
        # 保存完整模型
        if args.save:
            save_reconstructed_model(model, args.save)
        
        # 导出为ONNX
        if args.export_onnx:
            print("\n" + "=" * 80)
            print("导出为ONNX格式")
            print("=" * 80)
            
            # 创建虚拟输入
            input_shape = (model.seq_len, 1, model.feature_dim)
            dummy_input = torch.randn(*input_shape)
            
            print(f"输入形状: {input_shape}")
            print(f"导出到: {args.export_onnx}")
            
            torch.onnx.export(
                model,
                dummy_input,
                args.export_onnx,
                export_params=True,
                opset_version=11,
                do_constant_folding=True,
                input_names=['input'],
                output_names=['output'],
                dynamic_axes={
                    'input': {1: 'batch_size'},
                    'output': {1: 'batch_size'}
                }
            )
            print("✓ ONNX导出成功")
        
        return 0
        
    except Exception as e:
        print(f"错误: {e}", file=sys.stderr)
        if args.verbose:
            import traceback
            traceback.print_exc()
        return 1


if __name__ == '__main__':
    sys.exit(main())
