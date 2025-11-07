"""
Ablation Study Script for CNN/DailyMail Dataset
消融实验：测试不同组件对模型性能的影响
"""
import torch
import argparse
import json
import os
from train import set_seed, main as train_main
from src.model import Transformer
from src.dataset import load_translation_data, create_dataloaders
from src.trainer import Trainer
import matplotlib.pyplot as plt


def run_ablation_experiment(config_name, config, train_loader, val_loader, test_loader,
                            src_vocab_size, tgt_vocab_size, pad_idx, device, num_epochs=20):
    """
    运行单个消融实验
    
    Args:
        config_name: 配置名称
        config: 模型配置
        train_loader: 训练数据加载器
        val_loader: 验证数据加载器
        test_loader: 测试数据加载器
        src_vocab_size: 源语言词汇表大小
        tgt_vocab_size: 目标语言词汇表大小
        pad_idx: padding索引
        device: 设备
        num_epochs: 训练轮数
    
    Returns:
        results: 实验结果字典
    """
    print(f"\n{'='*50}")
    print(f"运行实验: {config_name}")
    print(f"{'='*50}")
    
    # 创建模型
    model = Transformer(
        src_vocab_size=src_vocab_size,
        tgt_vocab_size=tgt_vocab_size,
        d_model=config['d_model'],
        num_heads=config['num_heads'],
        num_encoder_layers=config['num_encoder_layers'],
        num_decoder_layers=config['num_decoder_layers'],
        d_ff=config['d_ff'],
        max_len=5000,
        dropout=config['dropout'],
        activation=config['activation'],
        pad_idx=pad_idx
    )
    
    model = model.to(device)
    
    print(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")
    
    # 训练配置
    train_config = {
        'd_model': config['d_model'],
        'num_heads': config['num_heads'],
        'num_encoder_layers': config['num_encoder_layers'],
        'num_decoder_layers': config['num_decoder_layers'],
        'd_ff': config['d_ff'],
        'dropout': config['dropout'],
        'activation': config['activation'],
        'batch_size': 64,
        'learning_rate': 0.0001,
        'warmup_steps': 2000,
        'clip_grad': 1.0,
        'pad_idx': pad_idx,
        'save_dir': f'checkpoints_ablation/{config_name}',
        'save_interval': 10,
        'seed': 42
    }
    
    os.makedirs(train_config['save_dir'], exist_ok=True)
    
    # 创建训练器
    trainer = Trainer(model, train_loader, val_loader, train_config, device)
    
    # 训练模型
    trainer.train(num_epochs=num_epochs)
    
    # 在测试集上评估
    trainer.val_loader = test_loader
    test_loss, test_ppl = trainer.evaluate()
    
    print(f"\n{config_name} - Test Loss: {test_loss:.4f}, Test PPL: {test_ppl:.4f}")
    
    # 返回结果
    results = {
        'config_name': config_name,
        'config': config,
        'train_losses': trainer.train_losses,
        'val_losses': trainer.val_losses,
        'train_ppls': trainer.train_ppls,
        'val_ppls': trainer.val_ppls,
        'test_loss': test_loss,
        'test_ppl': test_ppl,
        'num_params': sum(p.numel() for p in model.parameters())
    }
    
    return results


def main():
    """主函数：运行所有消融实验"""
    
    # 设置随机种子
    set_seed(42)
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 加载数据
    print("\n=== 加载 CNN/DailyMail 数据集 ===")
    train_dataset, val_dataset, test_dataset, src_vocab, tgt_vocab = load_translation_data(
        version='3.0.0',
        max_samples=10000,
        max_vocab_size=10000
    )
    
    train_loader, val_loader, test_loader = create_dataloaders(
        train_dataset, val_dataset, test_dataset,
        batch_size=64,
        num_workers=0
    )
    
    # 定义消融实验配置
    ablation_configs = {
        'baseline': {
            'd_model': 256,
            'num_heads': 8,
            'num_encoder_layers': 3,
            'num_decoder_layers': 3,
            'd_ff': 1024,
            'dropout': 0.1,
            'activation': 'relu'
        },
        'fewer_heads': {
            'd_model': 256,
            'num_heads': 4,  # 减少注意力头数
            'num_encoder_layers': 3,
            'num_decoder_layers': 3,
            'd_ff': 1024,
            'dropout': 0.1,
            'activation': 'relu'
        },
        'fewer_layers': {
            'd_model': 256,
            'num_heads': 8,
            'num_encoder_layers': 2,  # 减少层数
            'num_decoder_layers': 2,
            'd_ff': 1024,
            'dropout': 0.1,
            'activation': 'relu'
        },
        'smaller_ffn': {
            'd_model': 256,
            'num_heads': 8,
            'num_encoder_layers': 3,
            'num_decoder_layers': 3,
            'd_ff': 512,  # 减小FFN维度
            'dropout': 0.1,
            'activation': 'relu'
        },
        'higher_dropout': {
            'd_model': 256,
            'num_heads': 8,
            'num_encoder_layers': 3,
            'num_decoder_layers': 3,
            'd_ff': 1024,
            'dropout': 0.3,  # 增加dropout
            'activation': 'relu'
        },
        'gelu_activation': {
            'd_model': 256,
            'num_heads': 8,
            'num_encoder_layers': 3,
            'num_decoder_layers': 3,
            'd_ff': 1024,
            'dropout': 0.1,
            'activation': 'gelu'  # 使用GELU激活函数
        }
    }
    
    # 运行所有消融实验
    all_results = {}
    
    for config_name, config in ablation_configs.items():
        try:
            results = run_ablation_experiment(
                config_name, config,
                train_loader, val_loader, test_loader,
                len(src_vocab), len(tgt_vocab),
                src_vocab.pad_idx, device,
                num_epochs=20
            )
            all_results[config_name] = results
        except Exception as e:
            print(f"实验 {config_name} 失败: {str(e)}")
            continue
    
    # 保存所有结果
    os.makedirs('results', exist_ok=True)
    with open('results/ablation_results.json', 'w') as f:
        # 转换为可JSON序列化的格式
        serializable_results = {}
        for name, result in all_results.items():
            serializable_results[name] = {
                'config': result['config'],
                'test_loss': float(result['test_loss']),
                'test_ppl': float(result['test_ppl']),
                'num_params': result['num_params']
            }
        json.dump(serializable_results, f, indent=2)
    
    # 绘制对比图
    plot_ablation_results(all_results)
    
    # 打印总结
    print("\n" + "="*50)
    print("消融实验总结")
    print("="*50)
    for name, result in all_results.items():
        print(f"{name:20s} | Test Loss: {result['test_loss']:.4f} | Test PPL: {result['test_ppl']:6.2f} | Params: {result['num_params']:,}")


def plot_ablation_results(all_results):
    """绘制消融实验结果对比图"""
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. 验证集Loss对比
    ax = axes[0, 0]
    for name, result in all_results.items():
        epochs = range(1, len(result['val_losses']) + 1)
        ax.plot(epochs, result['val_losses'], label=name, marker='o', markersize=3)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Validation Loss')
    ax.set_title('Validation Loss Comparison')
    ax.legend()
    ax.grid(True)
    
    # 2. 验证集PPL对比
    ax = axes[0, 1]
    for name, result in all_results.items():
        epochs = range(1, len(result['val_ppls']) + 1)
        ax.plot(epochs, result['val_ppls'], label=name, marker='o', markersize=3)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Validation Perplexity')
    ax.set_title('Validation Perplexity Comparison')
    ax.legend()
    ax.grid(True)
    
    # 3. 测试集性能对比（柱状图）
    ax = axes[1, 0]
    names = list(all_results.keys())
    test_losses = [all_results[name]['test_loss'] for name in names]
    ax.bar(range(len(names)), test_losses)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=45, ha='right')
    ax.set_ylabel('Test Loss')
    ax.set_title('Test Loss Comparison')
    ax.grid(True, axis='y')
    
    # 4. 参数量 vs 性能
    ax = axes[1, 1]
    num_params = [all_results[name]['num_params'] for name in names]
    test_ppls = [all_results[name]['test_ppl'] for name in names]
    ax.scatter(num_params, test_ppls, s=100)
    for i, name in enumerate(names):
        ax.annotate(name, (num_params[i], test_ppls[i]), 
                   xytext=(5, 5), textcoords='offset points', fontsize=8)
    ax.set_xlabel('Number of Parameters')
    ax.set_ylabel('Test Perplexity')
    ax.set_title('Model Size vs Performance')
    ax.grid(True)
    
    plt.tight_layout()
    plt.savefig('results/ablation_comparison.png', dpi=300)
    print("\n消融实验对比图已保存到 results/ablation_comparison.png")


if __name__ == '__main__':
    main()

