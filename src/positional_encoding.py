"""
Positional Encoding Implementation
"""
import torch
import torch.nn as nn
import math


class PositionalEncoding(nn.Module):
    """
    位置编码（Positional Encoding）
    
    数学公式：
    PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
    
    其中：
    - pos: 位置索引 (0, 1, 2, ...)
    - i: 维度索引 (0, 1, 2, ..., d_model/2)
    - d_model: 模型维度
    """
    
    def __init__(self, d_model, max_len=5000, dropout=0.1):
        """
        Args:
            d_model: 模型维度
            max_len: 最大序列长度
            dropout: dropout概率
        """
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        # 创建位置编码矩阵：shape (max_len, d_model)
        pe = torch.zeros(max_len, d_model)
        
        # 位置索引：shape (max_len, 1)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        
        # 计算div_term用于缩放
        # div_term = 10000^(2i/d_model) = exp(2i * -log(10000) / d_model)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        # 计算PE
        pe[:, 0::2] = torch.sin(position * div_term)  # 偶数位置使用sin
        pe[:, 1::2] = torch.cos(position * div_term)  # 奇数位置使用cos
        
        # 添加batch维度：shape (1, max_len, d_model)
        pe = pe.unsqueeze(0)
        
        # 注册为buffer（不是模型参数，但需要保存在state_dict中）
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        """
        Args:
            x: shape (batch_size, seq_len, d_model)
        Returns:
            output: shape (batch_size, seq_len, d_model)
        """
        # 将位置编码加到输入上
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class LearnedPositionalEncoding(nn.Module):
    """
    可学习的位置编码（Learned Positional Encoding）
    作为对比实验使用
    """
    
    def __init__(self, d_model, max_len=5000, dropout=0.1):
        """
        Args:
            d_model: 模型维度
            max_len: 最大序列长度
            dropout: dropout概率
        """
        super(LearnedPositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        # 可学习的位置嵌入
        self.pe = nn.Embedding(max_len, d_model)
    
    def forward(self, x):
        """
        Args:
            x: shape (batch_size, seq_len, d_model)
        Returns:
            output: shape (batch_size, seq_len, d_model)
        """
        batch_size, seq_len, d_model = x.size()
        
        # 创建位置索引
        positions = torch.arange(seq_len, device=x.device).unsqueeze(0).expand(batch_size, -1)
        
        # 获取位置编码并加到输入上
        x = x + self.pe(positions)
        return self.dropout(x)

