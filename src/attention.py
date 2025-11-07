"""
Multi-Head Self-Attention Implementation
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class MultiHeadAttention(nn.Module):
    """
    Multi-Head Self-Attention Mechanism
    
    数学公式：
    Attention(Q, K, V) = softmax(QK^T / sqrt(d_k))V
    MultiHead(Q, K, V) = Concat(head_1, ..., head_h)W^O
    where head_i = Attention(QW_i^Q, KW_i^K, VW_i^V)
    """
    
    def __init__(self, d_model, num_heads, dropout=0.1):
        """
        Args:
            d_model: 模型维度
            num_heads: 注意力头数
            dropout: dropout概率
        """
        super(MultiHeadAttention, self).__init__()
        assert d_model % num_heads == 0, "d_model必须能被num_heads整除"
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads  # 每个头的维度
        
        # 定义Q, K, V的线性变换矩阵
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        
        # 输出线性变换
        self.W_o = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(self.d_k)
        
    def split_heads(self, x, batch_size):
        """
        将输入分割成多个头
        Args:
            x: shape (batch_size, seq_len, d_model)
        Returns:
            shape (batch_size, num_heads, seq_len, d_k)
        """
        x = x.view(batch_size, -1, self.num_heads, self.d_k)
        return x.transpose(1, 2)
    
    def forward(self, query, key, value, mask=None):
        """
        Args:
            query: shape (batch_size, seq_len_q, d_model)
            key: shape (batch_size, seq_len_k, d_model)
            value: shape (batch_size, seq_len_v, d_model)
            mask: shape (batch_size, 1, seq_len_q, seq_len_k) 或 (batch_size, seq_len_q, seq_len_k)
        Returns:
            output: shape (batch_size, seq_len_q, d_model)
            attention_weights: shape (batch_size, num_heads, seq_len_q, seq_len_k)
        """
        batch_size = query.size(0)
        
        # 1. 线性变换：(batch_size, seq_len, d_model)
        Q = self.W_q(query)
        K = self.W_k(key)
        V = self.W_v(value)
        
        # 2. 分割多头：(batch_size, num_heads, seq_len, d_k)
        Q = self.split_heads(Q, batch_size)
        K = self.split_heads(K, batch_size)
        V = self.split_heads(V, batch_size)
        
        # 3. 计算注意力分数：QK^T / sqrt(d_k)
        # (batch_size, num_heads, seq_len_q, d_k) @ (batch_size, num_heads, d_k, seq_len_k)
        # -> (batch_size, num_heads, seq_len_q, seq_len_k)
        attention_scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale
        
        # 4. 应用mask（如果提供）
        if mask is not None:
            # 确保mask有正确的维度
            if mask.dim() == 3:
                mask = mask.unsqueeze(1)  # (batch_size, 1, seq_len_q, seq_len_k)
            attention_scores = attention_scores.masked_fill(mask == 0, -1e9)
        
        # 5. Softmax归一化
        attention_weights = F.softmax(attention_scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # 6. 加权求和：(batch_size, num_heads, seq_len_q, seq_len_k) @ (batch_size, num_heads, seq_len_v, d_k)
        # -> (batch_size, num_heads, seq_len_q, d_k)
        context = torch.matmul(attention_weights, V)
        
        # 7. 合并多头：(batch_size, num_heads, seq_len_q, d_k) -> (batch_size, seq_len_q, d_model)
        context = context.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        
        # 8. 输出线性变换
        output = self.W_o(context)
        
        return output, attention_weights


class ScaledDotProductAttention(nn.Module):
    """
    Scaled Dot-Product Attention (基础版本，用于教学)
    """
    
    def __init__(self, dropout=0.1):
        super(ScaledDotProductAttention, self).__init__()
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, Q, K, V, mask=None):
        """
        Args:
            Q: (batch_size, num_heads, seq_len_q, d_k)
            K: (batch_size, num_heads, seq_len_k, d_k)
            V: (batch_size, num_heads, seq_len_v, d_k)
            mask: (batch_size, 1, 1, seq_len_k)
        """
        d_k = Q.size(-1)
        
        # 计算注意力分数
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        
        attention = F.softmax(scores, dim=-1)
        attention = self.dropout(attention)
        
        output = torch.matmul(attention, V)
        
        return output, attention

