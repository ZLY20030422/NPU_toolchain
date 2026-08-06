import torch
import torch.nn as nn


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


class ActorModel(nn.Module):
    """
    Actor模型 - 基于Transformer编码器的策略网络
    
    这个模型使用Transformer编码器架构来处理序列状态输入
    
    参数说明:
        n_state: 总状态维度 (时间步 × 特征维度, 例如 52 = 4 × 13)
        n_action: 动作维度
        n_hidden: 隐藏层维度
        
    架构:
        输入(n_state) → Embedding(feature_dim→n_hidden) 
        → PositionalEncoding → TransformerEncoder 
        → FullyConnected(n_hidden→n_action)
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


# 在这里添加其他模型类定义
# class YourOtherModel(nn.Module):
#     ...
