"""
Position-wise Feed-Forward Network Implementation
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionWiseFeedForward(nn.Module):
    """
    Position-wise Feed-Forward Network
    
    数学公式：
    FFN(x) = max(0, xW_1 + b_1)W_2 + b_2
    或使用GELU激活函数：
    FFN(x) = GELU(xW_1 + b_1)W_2 + b_2
    """
    
    def __init__(self, d_model, d_ff, dropout=0.1, activation='relu'):
        """
        Args:
            d_model: 模型维度
            d_ff: 前馈网络隐藏层维度（通常是d_model的4倍）
            dropout: dropout概率
            activation: 激活函数类型 ('relu', 'gelu')
        """
        super(PositionWiseFeedForward, self).__init__()
        
        # 两层全连接网络
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        
        self.dropout = nn.Dropout(dropout)
        
        # 选择激活函数
        if activation == 'relu':
            self.activation = F.relu
        elif activation == 'gelu':
            self.activation = F.gelu
        else:
            raise ValueError(f"不支持的激活函数: {activation}")
    
    def forward(self, x):
        """
        Args:
            x: shape (batch_size, seq_len, d_model)
        Returns:
            output: shape (batch_size, seq_len, d_model)
        """
        # x -> fc1 -> activation -> dropout -> fc2 -> dropout
        output = self.fc1(x)
        output = self.activation(output)
        output = self.dropout(output)
        output = self.fc2(output)
        output = self.dropout(output)
        
        return output

