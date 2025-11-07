"""
Main Training Script for Transformer Model on CNN/DailyMail Dataset
"""
import torch
import argparse
import random
import numpy as np
import os
import json
from src.model import Transformer
from src.dataset import load_translation_data, create_dataloaders
from src.trainer import Trainer


def set_seed(seed):
    """设置随机种子以保证可重复性"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='Train Transformer Model on CNN/DailyMail')
    
    # 数据参数
    parser.add_argument('--version', type=str, default='3.0.0',
                        help='CNN/DailyMail 数据集版本号')
    parser.add_argument('--max_samples', type=int, default=10000,
                        help='最大样本数（用于快速实验）')
    parser.add_argument('--max_vocab_size', type=int, default=10000,
                        help='最大词汇表大小')
    
    # 模型参数
    parser.add_argument('--d_model', type=int, default=256,
                        help='模型维度')
    parser.add_argument('--num_heads', type=int, default=8,
                        help='注意力头数')
    parser.add_argument('--num_encoder_layers', type=int, default=3,
                        help='编码器层数')
    parser.add_argument('--num_decoder_layers', type=int, default=3,
                        help='解码器层数')
    parser.add_argument('--d_ff', type=int, default=1024,
                        help='前馈网络隐藏层维度')
    parser.add_argument('--dropout', type=float, default=0.1,
                        help='Dropout概率')
    parser.add_argument('--activation', type=str, default='relu',
                        choices=['relu', 'gelu'],
                        help='激活函数')
    
    # 训练参数
    parser.add_argument('--batch_size', type=int, default=64,
                        help='批大小')
    parser.add_argument('--num_epochs', type=int, default=30,
                        help='训练轮数')
    parser.add_argument('--learning_rate', type=float, default=0.0001,
                        help='初始学习率')
    parser.add_argument('--warmup_steps', type=int, default=4000,
                        help='Warmup步数')
    parser.add_argument('--clip_grad', type=float, default=1.0,
                        help='梯度裁剪阈值')
    
    # 其他参数
    parser.add_argument('--seed', type=int, default=42,
                        help='随机种子')
    parser.add_argument('--save_dir', type=str, default='checkpoints',
                        help='模型保存目录')
    parser.add_argument('--save_interval', type=int, default=5,
                        help='保存checkpoint的间隔（epoch）')
    parser.add_argument('--device', type=str, default='cuda',
                        choices=['cuda', 'cpu'],
                        help='训练设备')
    
    return parser.parse_args()


def main():
    # 解析参数
    args = parse_args()
    
    # 设置随机种子
    set_seed(args.seed)
    print(f"随机种子: {args.seed}")
    
    # 设置设备
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 加载数据
    print("\n=== 加载 CNN/DailyMail 数据集 ===")
    train_dataset, val_dataset, test_dataset, src_vocab, tgt_vocab = load_translation_data(
        version=args.version,
        max_samples=args.max_samples,
        max_vocab_size=args.max_vocab_size
    )
    
    # 创建数据加载器
    train_loader, val_loader, test_loader = create_dataloaders(
        train_dataset, val_dataset, test_dataset,
        batch_size=args.batch_size,
        num_workers=0
    )
    
    # 保存词汇表
    os.makedirs('checkpoints', exist_ok=True)
    torch.save({
        'src_vocab': src_vocab,
        'tgt_vocab': tgt_vocab
    }, os.path.join('checkpoints', 'vocabs.pt'))
    
    # 创建模型
    print("\n=== 创建模型 ===")
    model = Transformer(
        src_vocab_size=len(src_vocab),
        tgt_vocab_size=len(tgt_vocab),
        d_model=args.d_model,
        num_heads=args.num_heads,
        num_encoder_layers=args.num_encoder_layers,
        num_decoder_layers=args.num_decoder_layers,
        d_ff=args.d_ff,
        max_len=5000,
        dropout=args.dropout,
        activation=args.activation,
        pad_idx=src_vocab.pad_idx
    )
    
    model = model.to(device)
    
    print(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")
    
    # 创建配置字典
    config = {
        'd_model': args.d_model,
        'num_heads': args.num_heads,
        'num_encoder_layers': args.num_encoder_layers,
        'num_decoder_layers': args.num_decoder_layers,
        'd_ff': args.d_ff,
        'dropout': args.dropout,
        'activation': args.activation,
        'batch_size': args.batch_size,
        'learning_rate': args.learning_rate,
        'warmup_steps': args.warmup_steps,
        'clip_grad': args.clip_grad,
        'pad_idx': src_vocab.pad_idx,
        'save_dir': args.save_dir,
        'save_interval': args.save_interval,
        'seed': args.seed
    }
    
    # 保存配置
    with open(os.path.join('checkpoints', 'config.json'), 'w') as f:
        json.dump(config, f, indent=2)
    
    # 创建训练器
    trainer = Trainer(model, train_loader, val_loader, config, device)
    
    # 训练模型
    print("\n=== 开始训练 ===")
    trainer.train(num_epochs=args.num_epochs)
    
    # 在测试集上评估
    print("\n=== 测试集评估 ===")
    trainer.val_loader = test_loader
    test_loss, test_ppl = trainer.evaluate()
    print(f"Test Loss: {test_loss:.4f}, Test PPL: {test_ppl:.4f}")
    
    # 保存测试结果
    with open('results/test_results.json', 'w') as f:
        json.dump({
            'test_loss': test_loss,
            'test_ppl': test_ppl
        }, f, indent=2)


if __name__ == '__main__':
    main()

