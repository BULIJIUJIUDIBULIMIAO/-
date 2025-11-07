"""
Complete Transformer Model Implementation
"""
import torch
import torch.nn as nn
import math
from src.layers import EncoderLayer, DecoderLayer
from src.positional_encoding import PositionalEncoding


class TransformerEncoder(nn.Module):
    """
    Transformer Encoder
    由多个EncoderLayer堆叠而成
    """
    
    def __init__(self, vocab_size, d_model=512, num_heads=8, num_layers=6, 
                 d_ff=2048, max_len=5000, dropout=0.1, activation='relu'):
        """
        Args:
            vocab_size: 词汇表大小
            d_model: 模型维度
            num_heads: 注意力头数
            num_layers: encoder层数
            d_ff: FFN隐藏层维度
            max_len: 最大序列长度
            dropout: dropout概率
            activation: 激活函数
        """
        super(TransformerEncoder, self).__init__()
        
        self.d_model = d_model
        
        # Token Embedding
        self.embedding = nn.Embedding(vocab_size, d_model)
        
        # Positional Encoding
        self.positional_encoding = PositionalEncoding(d_model, max_len, dropout)
        
        # Encoder Layers
        self.encoder_layers = nn.ModuleList([
            EncoderLayer(d_model, num_heads, d_ff, dropout, activation)
            for _ in range(num_layers)
        ])
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, src, src_mask=None):
        """
        Args:
            src: shape (batch_size, src_seq_len)
            src_mask: shape (batch_size, 1, src_seq_len, src_seq_len)
        Returns:
            output: shape (batch_size, src_seq_len, d_model)
            attention_weights: list of attention weights from each layer
        """
        # Embedding + Positional Encoding
        x = self.embedding(src) * math.sqrt(self.d_model)
        x = self.positional_encoding(x)
        
        attention_weights_list = []
        
        # Pass through encoder layers
        for encoder_layer in self.encoder_layers:
            x, attention_weights = encoder_layer(x, src_mask)
            attention_weights_list.append(attention_weights)
        
        return x, attention_weights_list


class TransformerDecoder(nn.Module):
    """
    Transformer Decoder
    由多个DecoderLayer堆叠而成
    """
    
    def __init__(self, vocab_size, d_model=512, num_heads=8, num_layers=6,
                 d_ff=2048, max_len=5000, dropout=0.1, activation='relu'):
        """
        Args:
            vocab_size: 词汇表大小
            d_model: 模型维度
            num_heads: 注意力头数
            num_layers: decoder层数
            d_ff: FFN隐藏层维度
            max_len: 最大序列长度
            dropout: dropout概率
            activation: 激活函数
        """
        super(TransformerDecoder, self).__init__()
        
        self.d_model = d_model
        
        # Token Embedding
        self.embedding = nn.Embedding(vocab_size, d_model)
        
        # Positional Encoding
        self.positional_encoding = PositionalEncoding(d_model, max_len, dropout)
        
        # Decoder Layers
        self.decoder_layers = nn.ModuleList([
            DecoderLayer(d_model, num_heads, d_ff, dropout, activation)
            for _ in range(num_layers)
        ])
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, tgt, encoder_output, src_mask=None, tgt_mask=None):
        """
        Args:
            tgt: shape (batch_size, tgt_seq_len)
            encoder_output: shape (batch_size, src_seq_len, d_model)
            src_mask: shape (batch_size, 1, 1, src_seq_len)
            tgt_mask: shape (batch_size, 1, tgt_seq_len, tgt_seq_len)
        Returns:
            output: shape (batch_size, tgt_seq_len, d_model)
            self_attention_weights: list of self-attention weights
            cross_attention_weights: list of cross-attention weights
        """
        # Embedding + Positional Encoding
        x = self.embedding(tgt) * math.sqrt(self.d_model)
        x = self.positional_encoding(x)
        
        self_attention_weights_list = []
        cross_attention_weights_list = []
        
        # Pass through decoder layers
        for decoder_layer in self.decoder_layers:
            x, self_attn_weights, cross_attn_weights = decoder_layer(
                x, encoder_output, src_mask, tgt_mask
            )
            self_attention_weights_list.append(self_attn_weights)
            cross_attention_weights_list.append(cross_attn_weights)
        
        return x, self_attention_weights_list, cross_attention_weights_list


class Transformer(nn.Module):
    """
    Complete Transformer Model (Encoder-Decoder Architecture)
    """
    
    def __init__(self, src_vocab_size, tgt_vocab_size, d_model=512, num_heads=8,
                 num_encoder_layers=6, num_decoder_layers=6, d_ff=2048,
                 max_len=5000, dropout=0.1, activation='relu', pad_idx=0):
        """
        Args:
            src_vocab_size: 源语言词汇表大小
            tgt_vocab_size: 目标语言词汇表大小
            d_model: 模型维度
            num_heads: 注意力头数
            num_encoder_layers: encoder层数
            num_decoder_layers: decoder层数
            d_ff: FFN隐藏层维度
            max_len: 最大序列长度
            dropout: dropout概率
            activation: 激活函数
            pad_idx: padding token的索引
        """
        super(Transformer, self).__init__()
        
        self.pad_idx = pad_idx
        
        # Encoder
        self.encoder = TransformerEncoder(
            src_vocab_size, d_model, num_heads, num_encoder_layers,
            d_ff, max_len, dropout, activation
        )
        
        # Decoder
        self.decoder = TransformerDecoder(
            tgt_vocab_size, d_model, num_heads, num_decoder_layers,
            d_ff, max_len, dropout, activation
        )
        
        # Final Linear Layer (projection to vocabulary)
        self.fc_out = nn.Linear(d_model, tgt_vocab_size)
        
        # 初始化参数
        self._init_parameters()
    
    def _init_parameters(self):
        """Xavier初始化"""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    
    def make_src_mask(self, src):
        """
        创建source mask（padding mask）
        Args:
            src: shape (batch_size, src_seq_len)
        Returns:
            src_mask: shape (batch_size, 1, 1, src_seq_len)
        """
        src_mask = (src != self.pad_idx).unsqueeze(1).unsqueeze(2)
        return src_mask
    
    def make_tgt_mask(self, tgt):
        """
        创建target mask（padding mask + look-ahead mask）
        Args:
            tgt: shape (batch_size, tgt_seq_len)
        Returns:
            tgt_mask: shape (batch_size, 1, tgt_seq_len, tgt_seq_len)
        """
        batch_size, tgt_len = tgt.shape
        
        # Padding mask
        tgt_padding_mask = (tgt != self.pad_idx).unsqueeze(1).unsqueeze(2)
        # shape: (batch_size, 1, 1, tgt_seq_len)
        
        # Look-ahead mask (下三角矩阵)
        tgt_sub_mask = torch.tril(torch.ones((tgt_len, tgt_len), device=tgt.device)).bool()
        # shape: (tgt_seq_len, tgt_seq_len)
        
        # 合并两个mask
        tgt_mask = tgt_padding_mask & tgt_sub_mask
        # shape: (batch_size, 1, tgt_seq_len, tgt_seq_len)
        
        return tgt_mask
    
    def forward(self, src, tgt):
        """
        Args:
            src: shape (batch_size, src_seq_len)
            tgt: shape (batch_size, tgt_seq_len)
        Returns:
            output: shape (batch_size, tgt_seq_len, tgt_vocab_size)
        """
        # 创建masks
        src_mask = self.make_src_mask(src)
        tgt_mask = self.make_tgt_mask(tgt)
        
        # Encoder
        encoder_output, _ = self.encoder(src, src_mask)
        
        # Decoder
        decoder_output, _, _ = self.decoder(tgt, encoder_output, src_mask, tgt_mask)
        
        # Final projection
        output = self.fc_out(decoder_output)
        
        return output
    
    def encode(self, src):
        """仅运行encoder（用于推理）"""
        src_mask = self.make_src_mask(src)
        encoder_output, _ = self.encoder(src, src_mask)
        return encoder_output
    
    def decode(self, tgt, encoder_output, src_mask):
        """仅运行decoder（用于推理）"""
        tgt_mask = self.make_tgt_mask(tgt)
        decoder_output, _, _ = self.decoder(tgt, encoder_output, src_mask, tgt_mask)
        output = self.fc_out(decoder_output)
        return output


class TransformerEncoderOnly(nn.Module):
    """
    Transformer Encoder-Only Model (用于分类等任务)
    """
    
    def __init__(self, vocab_size, num_classes, d_model=512, num_heads=8,
                 num_layers=6, d_ff=2048, max_len=5000, dropout=0.1,
                 activation='relu', pad_idx=0):
        """
        Args:
            vocab_size: 词汇表大小
            num_classes: 分类类别数
            其他参数同上
        """
        super(TransformerEncoderOnly, self).__init__()
        
        self.pad_idx = pad_idx
        
        # Encoder
        self.encoder = TransformerEncoder(
            vocab_size, d_model, num_heads, num_layers,
            d_ff, max_len, dropout, activation
        )
        
        # Classification head
        self.fc_out = nn.Linear(d_model, num_classes)
        
        # 初始化参数
        self._init_parameters()
    
    def _init_parameters(self):
        """Xavier初始化"""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    
    def make_src_mask(self, src):
        """创建source mask"""
        src_mask = (src != self.pad_idx).unsqueeze(1).unsqueeze(2)
        return src_mask
    
    def forward(self, src):
        """
        Args:
            src: shape (batch_size, src_seq_len)
        Returns:
            output: shape (batch_size, num_classes)
        """
        # 创建mask
        src_mask = self.make_src_mask(src)
        
        # Encoder
        encoder_output, _ = self.encoder(src, src_mask)
        
        # 使用[CLS] token或平均池化
        # 这里使用第一个token（类似BERT的[CLS]）
        cls_output = encoder_output[:, 0, :]
        
        # Classification
        output = self.fc_out(cls_output)
        
        return output

