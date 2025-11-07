"""
CNN/DailyMail Dataset Loading and Processing using Hugging Face Datasets
"""
import torch
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
from collections import Counter
import numpy as np
import random


class Vocabulary:
    """词汇表类"""
    
    def __init__(self, max_size=None, min_freq=1):
        self.max_size = max_size
        self.min_freq = min_freq
        
        # 特殊token
        self.pad_token = '<PAD>'
        self.unk_token = '<UNK>'
        self.bos_token = '<BOS>'
        self.eos_token = '<EOS>'
        
        # token到index的映射
        self.token2idx = {
            self.pad_token: 0,
            self.unk_token: 1,
            self.bos_token: 2,
            self.eos_token: 3
        }
        
        # index到token的映射
        self.idx2token = {v: k for k, v in self.token2idx.items()}
        
        self.pad_idx = 0
        self.unk_idx = 1
        self.bos_idx = 2
        self.eos_idx = 3
    
    def build_vocabulary(self, texts):
        """
        从文本列表构建词汇表
        Args:
            texts: list of tokenized texts (list of list of tokens)
        """
        # 统计词频
        counter = Counter()
        for tokens in texts:
            counter.update(tokens)
        
        # 过滤低频词
        tokens = [token for token, freq in counter.items() if freq >= self.min_freq]
        
        # 限制词汇表大小
        if self.max_size is not None:
            tokens = sorted(tokens, key=lambda x: counter[x], reverse=True)[:self.max_size - 4]
        
        # 添加到词汇表
        for token in tokens:
            if token not in self.token2idx:
                idx = len(self.token2idx)
                self.token2idx[token] = idx
                self.idx2token[idx] = token
    
    def encode(self, tokens):
        """将token列表转换为index列表"""
        return [self.token2idx.get(token, self.unk_idx) for token in tokens]
    
    def decode(self, indices):
        """将index列表转换为token列表"""
        return [self.idx2token.get(idx, self.unk_token) for idx in indices]
    
    def __len__(self):
        return len(self.token2idx)


class TranslationDataset(Dataset):
    """文本摘要数据集 (CNN/DailyMail)"""
    
    def __init__(self, src_texts, tgt_texts, src_vocab, tgt_vocab, max_len=100):
        """
        Args:
            src_texts: 源文本列表（新闻文章）
            tgt_texts: 目标文本列表（摘要）
            src_vocab: 源文本词汇表
            tgt_vocab: 目标文本词汇表
            max_len: 最大序列长度
        """
        self.src_texts = src_texts
        self.tgt_texts = tgt_texts
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab
        self.max_len = max_len
    
    def __len__(self):
        return len(self.src_texts)
    
    def __getitem__(self, idx):
        src_tokens = self.src_texts[idx][:self.max_len]
        tgt_tokens = self.tgt_texts[idx][:self.max_len]
        
        # 添加BOS和EOS token
        src_tokens = [self.src_vocab.bos_token] + src_tokens + [self.src_vocab.eos_token]
        tgt_tokens = [self.tgt_vocab.bos_token] + tgt_tokens + [self.tgt_vocab.eos_token]
        
        # 转换为indices
        src_indices = self.src_vocab.encode(src_tokens)
        tgt_indices = self.tgt_vocab.encode(tgt_tokens)
        
        return {
            'src': torch.tensor(src_indices, dtype=torch.long),
            'tgt': torch.tensor(tgt_indices, dtype=torch.long),
            'src_len': len(src_indices),
            'tgt_len': len(tgt_indices)
        }


def collate_fn(batch):
    """
    自定义collate函数，用于padding
    """
    src_batch = [item['src'] for item in batch]
    tgt_batch = [item['tgt'] for item in batch]
    
    # Padding
    src_batch = torch.nn.utils.rnn.pad_sequence(src_batch, batch_first=True, padding_value=0)
    tgt_batch = torch.nn.utils.rnn.pad_sequence(tgt_batch, batch_first=True, padding_value=0)
    
    return {
        'src': src_batch,
        'tgt': tgt_batch
    }


def load_translation_data(version='3.0.0', max_samples=10000, max_vocab_size=10000):
    """
    使用 Hugging Face Datasets 加载 CNN/DailyMail 数据集
    
    按照官方文档 (https://huggingface.co/docs/hub/datasets-usage) 使用 load_dataset() 加载数据
    
    Args:
        version: CNN/DailyMail 数据集版本号 (默认: 3.0.0)
        max_samples: 最大样本数（用于快速实验）
        max_vocab_size: 最大词汇表大小
    
    Returns:
        train_dataset, val_dataset, test_dataset, src_vocab, tgt_vocab
    """
    dataset_name = 'abisee/cnn_dailymail'
    
    print(f"\n{'='*70}")
    print(f"使用 Hugging Face Datasets 加载 CNN/DailyMail 数据集")
    print(f"{'='*70}")
    print(f"数据集: {dataset_name}")
    print(f"版本: {version}")
    print(f"任务类型: 文本摘要 (article → highlights)")
    print(f"\n按照官方文档使用 load_dataset() 函数...")
    print(f"{'='*70}\n")
    
    # 按照官方文档标准方式加载数据集
    print(f"正在执行: load_dataset('{dataset_name}', '{version}')")
    dataset = load_dataset(dataset_name, version)
    
    print(f"\n✓ 成功加载数据集！")
    print(f"可用的数据分割: {list(dataset.keys())}")
    
    # 提取训练、验证和测试集
    if 'train' in dataset:
        train_data = dataset['train']
        if max_samples:
            train_data = train_data.select(range(min(max_samples, len(train_data))))
    else:
        raise ValueError("数据集中没有训练集")
    
    if 'validation' in dataset:
        val_data = dataset['validation']
        if max_samples:
            val_data = val_data.select(range(min(max_samples // 10, len(val_data))))
    else:
        # 如果没有验证集，从训练集分割
        split_idx = int(len(train_data) * 0.9)
        val_data = train_data.select(range(split_idx, len(train_data)))
        train_data = train_data.select(range(split_idx))
    
    if 'test' in dataset:
        test_data = dataset['test']
        if max_samples:
            test_data = test_data.select(range(min(max_samples // 10, len(test_data))))
    else:
        test_data = val_data
    
    # 简单分词（按空格）
    def tokenize(text):
        return text.lower().split()
    
    # 处理数据
    def extract_summaries(data):
        """提取 CNN/DailyMail 数据集的文章和摘要"""
        src_texts = []
        tgt_texts = []
        
        for item in data:
            # CNN/DailyMail 数据集格式：article (长文本) -> highlights (摘要)
            src_text = item['article']
            tgt_text = item['highlights']
            
            src_tokens = tokenize(src_text)
            tgt_tokens = tokenize(tgt_text)
            
            # 过滤过长的文章/摘要
            max_src_len = 512  # 允许较长的源文本（新闻文章）
            max_tgt_len = 100  # 摘要相对较短
            
            if len(src_tokens) <= max_src_len and len(tgt_tokens) <= max_tgt_len:
                src_texts.append(src_tokens)
                tgt_texts.append(tgt_tokens)
        
        return src_texts, tgt_texts
    
    print("处理训练数据...")
    train_src, train_tgt = extract_summaries(train_data)
    print("处理验证数据...")
    val_src, val_tgt = extract_summaries(val_data)
    print("处理测试数据...")
    test_src, test_tgt = extract_summaries(test_data)
    
    print(f"训练样本数: {len(train_src)}")
    print(f"验证样本数: {len(val_src)}")
    print(f"测试样本数: {len(test_src)}")
    
    # 构建词汇表
    print("构建词汇表...")
    src_vocab = Vocabulary(max_size=max_vocab_size)
    tgt_vocab = Vocabulary(max_size=max_vocab_size)
    
    src_vocab.build_vocabulary(train_src)
    tgt_vocab.build_vocabulary(train_tgt)
    
    print(f"文章词汇表大小: {len(src_vocab)}")
    print(f"摘要词汇表大小: {len(tgt_vocab)}")
    
    # 创建数据集
    train_dataset = TranslationDataset(train_src, train_tgt, src_vocab, tgt_vocab)
    val_dataset = TranslationDataset(val_src, val_tgt, src_vocab, tgt_vocab)
    test_dataset = TranslationDataset(test_src, test_tgt, src_vocab, tgt_vocab)
    
    return train_dataset, val_dataset, test_dataset, src_vocab, tgt_vocab


def create_dataloaders(train_dataset, val_dataset, test_dataset, batch_size=32, num_workers=0):
    """
    创建数据加载器
    """
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=num_workers
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=num_workers
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=num_workers
    )
    
    return train_loader, val_loader, test_loader



