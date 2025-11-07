"""
Transformer Encoder and Decoder Layers
"""
import torch
import torch.nn as nn
from src.attention import MultiHeadAttention
from src.feedforward import PositionWiseFeedForward


class EncoderLayer(nn.Module):
    """
    Transformer Encoder Layer
    
    结构：
    1. Multi-Head Self-Attention + Residual + LayerNorm
    2. Position-wise FFN + Residual + LayerNorm
    """
    
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1, activation='relu'):
        """
        Args:
            d_model: 模型维度
            num_heads: 注意力头数
            d_ff: FFN隐藏层维度
            dropout: dropout概率
            activation: FFN激活函数
        """
        super(EncoderLayer, self).__init__()
        
        # Multi-Head Self-Attention
        self.self_attention = MultiHeadAttention(d_model, num_heads, dropout)
        
        # Position-wise Feed-Forward Network
        self.feed_forward = PositionWiseFeedForward(d_model, d_ff, dropout, activation)
        
        # Layer Normalization
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        # Dropout
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
    
    def forward(self, x, mask=None):
        """
        Args:
            x: shape (batch_size, seq_len, d_model)
            mask: shape (batch_size, 1, seq_len, seq_len)
        Returns:
            output: shape (batch_size, seq_len, d_model)
            attention_weights: shape (batch_size, num_heads, seq_len, seq_len)
        """
        # 1. Multi-Head Self-Attention + Residual + LayerNorm
        attn_output, attention_weights = self.self_attention(x, x, x, mask)
        attn_output = self.dropout1(attn_output)
        x = self.norm1(x + attn_output)  # 残差连接 + LayerNorm
        
        # 2. Feed-Forward + Residual + LayerNorm
        ff_output = self.feed_forward(x)
        ff_output = self.dropout2(ff_output)
        output = self.norm2(x + ff_output)  # 残差连接 + LayerNorm
        
        return output, attention_weights


class DecoderLayer(nn.Module):
    """
    Transformer Decoder Layer
    
    结构：
    1. Masked Multi-Head Self-Attention + Residual + LayerNorm
    2. Multi-Head Cross-Attention + Residual + LayerNorm
    3. Position-wise FFN + Residual + LayerNorm
    """
    
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1, activation='relu'):
        """
        Args:
            d_model: 模型维度
            num_heads: 注意力头数
            d_ff: FFN隐藏层维度
            dropout: dropout概率
            activation: FFN激活函数
        """
        super(DecoderLayer, self).__init__()
        
        # Masked Multi-Head Self-Attention
        self.self_attention = MultiHeadAttention(d_model, num_heads, dropout)
        
        # Multi-Head Cross-Attention
        self.cross_attention = MultiHeadAttention(d_model, num_heads, dropout)
        
        # Position-wise Feed-Forward Network
        self.feed_forward = PositionWiseFeedForward(d_model, d_ff, dropout, activation)
        
        # Layer Normalization
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        
        # Dropout
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)
    
    def forward(self, x, encoder_output, src_mask=None, tgt_mask=None):
        """
        Args:
            x: decoder输入 shape (batch_size, tgt_seq_len, d_model)
            encoder_output: encoder输出 shape (batch_size, src_seq_len, d_model)
            src_mask: source mask shape (batch_size, 1, 1, src_seq_len)
            tgt_mask: target mask (look-ahead mask) shape (batch_size, 1, tgt_seq_len, tgt_seq_len)
        Returns:
            output: shape (batch_size, tgt_seq_len, d_model)
            self_attention_weights: shape (batch_size, num_heads, tgt_seq_len, tgt_seq_len)
            cross_attention_weights: shape (batch_size, num_heads, tgt_seq_len, src_seq_len)
        """
        # 1. Masked Multi-Head Self-Attention + Residual + LayerNorm
        self_attn_output, self_attention_weights = self.self_attention(x, x, x, tgt_mask)
        self_attn_output = self.dropout1(self_attn_output)
        x = self.norm1(x + self_attn_output)
        
        # 2. Multi-Head Cross-Attention + Residual + LayerNorm
        cross_attn_output, cross_attention_weights = self.cross_attention(
            x, encoder_output, encoder_output, src_mask
        )
        cross_attn_output = self.dropout2(cross_attn_output)
        x = self.norm2(x + cross_attn_output)
        
        # 3. Feed-Forward + Residual + LayerNorm
        ff_output = self.feed_forward(x)
        ff_output = self.dropout3(ff_output)
        output = self.norm3(x + ff_output)
        
        return output, self_attention_weights, cross_attention_weights

