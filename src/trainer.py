"""
Training and Evaluation Functions
"""
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import os
import json
import matplotlib.pyplot as plt
import numpy as np


class Trainer:
    """Transformer训练器"""
    
    def __init__(self, model, train_loader, val_loader, config, device):
        """
        Args:
            model: Transformer模型
            train_loader: 训练数据加载器
            val_loader: 验证数据加载器
            config: 配置字典
            device: 设备
        """
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = device
        
        # 损失函数（忽略padding）
        self.criterion = nn.CrossEntropyLoss(ignore_index=config['pad_idx'])
        
        # 优化器
        self.optimizer = optim.Adam(
            model.parameters(),
            lr=config['learning_rate'],
            betas=(0.9, 0.98),
            eps=1e-9
        )
        
        # 学习率调度器（使用Transformer论文中的warmup策略）
        self.scheduler = optim.lr_scheduler.LambdaLR(
            self.optimizer,
            lr_lambda=lambda step: self._lr_lambda(step)
        )
        
        # 记录训练历史
        self.train_losses = []
        self.val_losses = []
        self.train_ppls = []
        self.val_ppls = []
        self.best_val_loss = float('inf')
        
        # 创建保存目录
        os.makedirs(config['save_dir'], exist_ok=True)
        os.makedirs('results', exist_ok=True)
    
    def _lr_lambda(self, step):
        """
        学习率warmup策略
        lr = d_model^(-0.5) * min(step^(-0.5), step * warmup_steps^(-1.5))
        """
        d_model = self.config['d_model']
        warmup_steps = self.config['warmup_steps']
        step = max(step, 1)  # 避免除零
        
        return (d_model ** -0.5) * min(step ** -0.5, step * (warmup_steps ** -1.5))
    
    def train_epoch(self, epoch):
        """训练一个epoch"""
        self.model.train()
        total_loss = 0
        total_tokens = 0
        
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch}')
        
        for batch_idx, batch in enumerate(pbar):
            src = batch['src'].to(self.device)
            tgt = batch['tgt'].to(self.device)
            
            # tgt_input: 去掉最后一个token
            # tgt_output: 去掉第一个token（用于计算loss）
            tgt_input = tgt[:, :-1]
            tgt_output = tgt[:, 1:]
            
            # 前向传播
            self.optimizer.zero_grad()
            output = self.model(src, tgt_input)
            
            # 计算loss
            # output: (batch_size, tgt_seq_len-1, vocab_size)
            # tgt_output: (batch_size, tgt_seq_len-1)
            output = output.reshape(-1, output.size(-1))
            tgt_output = tgt_output.reshape(-1)
            
            loss = self.criterion(output, tgt_output)
            
            # 反向传播
            loss.backward()
            
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config['clip_grad'])
            
            # 更新参数
            self.optimizer.step()
            self.scheduler.step()
            
            # 统计
            total_loss += loss.item()
            num_tokens = (tgt_output != self.config['pad_idx']).sum().item()
            total_tokens += num_tokens
            
            # 更新进度条
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'ppl': f'{torch.exp(loss):.4f}',
                'lr': f'{self.scheduler.get_last_lr()[0]:.6f}'
            })
        
        avg_loss = total_loss / len(self.train_loader)
        avg_ppl = np.exp(avg_loss)
        
        return avg_loss, avg_ppl
    
    def evaluate(self):
        """评估模型"""
        self.model.eval()
        total_loss = 0
        total_tokens = 0
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc='Evaluating'):
                src = batch['src'].to(self.device)
                tgt = batch['tgt'].to(self.device)
                
                tgt_input = tgt[:, :-1]
                tgt_output = tgt[:, 1:]
                
                # 前向传播
                output = self.model(src, tgt_input)
                
                # 计算loss
                output = output.reshape(-1, output.size(-1))
                tgt_output = tgt_output.reshape(-1)
                
                loss = self.criterion(output, tgt_output)
                
                total_loss += loss.item()
                num_tokens = (tgt_output != self.config['pad_idx']).sum().item()
                total_tokens += num_tokens
        
        avg_loss = total_loss / len(self.val_loader)
        avg_ppl = np.exp(avg_loss)
        
        return avg_loss, avg_ppl
    
    def train(self, num_epochs):
        """训练模型"""
        print(f"开始训练，共{num_epochs}个epoch")
        print(f"设备: {self.device}")
        print(f"模型参数量: {sum(p.numel() for p in self.model.parameters()):,}")
        
        for epoch in range(1, num_epochs + 1):
            # 训练
            train_loss, train_ppl = self.train_epoch(epoch)
            self.train_losses.append(train_loss)
            self.train_ppls.append(train_ppl)
            
            # 评估
            val_loss, val_ppl = self.evaluate()
            self.val_losses.append(val_loss)
            self.val_ppls.append(val_ppl)
            
            print(f'Epoch {epoch}:')
            print(f'  Train Loss: {train_loss:.4f}, Train PPL: {train_ppl:.4f}')
            print(f'  Val Loss: {val_loss:.4f}, Val PPL: {val_ppl:.4f}')
            
            # 保存最佳模型
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.save_checkpoint(epoch, is_best=True)
                print(f'  保存最佳模型（Val Loss: {val_loss:.4f}）')
            
            # 定期保存checkpoint
            if epoch % self.config['save_interval'] == 0:
                self.save_checkpoint(epoch, is_best=False)
        
        # 保存训练历史
        self.save_training_history()
        
        # 绘制训练曲线
        self.plot_training_curves()
        
        print("训练完成！")
    
    def save_checkpoint(self, epoch, is_best=False):
        """保存checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'train_ppls': self.train_ppls,
            'val_ppls': self.val_ppls,
            'config': self.config
        }
        
        if is_best:
            save_path = os.path.join(self.config['save_dir'], 'best_model.pt')
        else:
            save_path = os.path.join(self.config['save_dir'], f'checkpoint_epoch_{epoch}.pt')
        
        torch.save(checkpoint, save_path)
    
    def save_training_history(self):
        """保存训练历史"""
        history = {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'train_ppls': self.train_ppls,
            'val_ppls': self.val_ppls
        }
        
        save_path = os.path.join('results', 'training_history.json')
        with open(save_path, 'w') as f:
            json.dump(history, f, indent=2)
    
    def plot_training_curves(self):
        """绘制训练曲线"""
        epochs = range(1, len(self.train_losses) + 1)
        
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        # Loss曲线
        axes[0].plot(epochs, self.train_losses, 'b-', label='Train Loss')
        axes[0].plot(epochs, self.val_losses, 'r-', label='Val Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].set_title('Training and Validation Loss')
        axes[0].legend()
        axes[0].grid(True)
        
        # Perplexity曲线
        axes[1].plot(epochs, self.train_ppls, 'b-', label='Train PPL')
        axes[1].plot(epochs, self.val_ppls, 'r-', label='Val PPL')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Perplexity')
        axes[1].set_title('Training and Validation Perplexity')
        axes[1].legend()
        axes[1].grid(True)
        
        plt.tight_layout()
        plt.savefig('results/training_curves.png', dpi=300)
        print("训练曲线已保存到 results/training_curves.png")

