# Transformer 模型实现与实验

本项目从零开始实现了完整的 Transformer 模型（包含 Encoder 和 Decoder），并在 CNN/DailyMail 文本摘要任务上进行训练和消融实验。

## 📋 项目结构

```
.
├── src/                          # 源代码目录
│   ├── __init__.py
│   ├── attention.py              # Multi-Head Attention实现
│   ├── feedforward.py            # Position-wise FFN实现
│   ├── positional_encoding.py   # 位置编码实现
│   ├── layers.py                 # Encoder和Decoder层
│   ├── model.py                  # 完整Transformer模型
│   ├── dataset.py                # 数据加载和处理
│   └── trainer.py                # 训练和评估逻辑
├── scripts/                      # 运行脚本
│   ├── run.sh                    # Linux/Mac训练脚本
│   ├── run.bat                   # Windows训练脚本
│   ├── run_ablation.sh           # Linux/Mac消融实验脚本
│   └── run_ablation.bat          # Windows消融实验脚本
├── results/                      # 实验结果（训练后生成）
│   ├── training_curves.png       # 训练曲线图
│   ├── training_history.json     # 训练历史数据
│   ├── test_results.json         # 测试集结果
│   ├── ablation_results.json     # 消融实验结果
│   └── ablation_comparison.png   # 消融实验对比图
├── checkpoints/                  # 模型检查点（训练后生成）
│   ├── best_model.pt             # 最佳模型
│   ├── config.json               # 训练配置
│   └── vocabs.pt                 # 词汇表
├── train.py                      # 主训练脚本
├── ablation_study.py             # 消融实验脚本
├── requirements.txt              # Python依赖
└── README.md                     # 本文件
```

## 🎯 核心组件实现

### 1. Multi-Head Self-Attention
- **文件**: `src/attention.py`
- **数学公式**:
  ```
  Attention(Q, K, V) = softmax(QK^T / sqrt(d_k))V
  MultiHead(Q, K, V) = Concat(head_1, ..., head_h)W^O
  where head_i = Attention(QW_i^Q, KW_i^K, VW_i^V)
  ```
- **实现特点**:
  - 支持自注意力和交叉注意力
  - 支持padding mask和look-ahead mask
  - 完整的多头机制实现

### 2. Position-wise Feed-Forward Network
- **文件**: `src/feedforward.py`
- **数学公式**:
  ```
  FFN(x) = max(0, xW_1 + b_1)W_2 + b_2
  或 FFN(x) = GELU(xW_1 + b_1)W_2 + b_2
  ```
- **实现特点**:
  - 支持ReLU和GELU激活函数
  - 两层全连接网络
  - Dropout正则化

### 3. Positional Encoding
- **文件**: `src/positional_encoding.py`
- **数学公式**:
  ```
  PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
  PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
  ```
- **实现特点**:
  - 固定的正弦/余弦位置编码
  - 可选的可学习位置编码（用于对比）

### 4. 残差连接与Layer Normalization
- **文件**: `src/layers.py`
- **结构**: 每个子层都使用残差连接和Layer Normalization
  ```
  output = LayerNorm(x + Sublayer(x))
  ```

### 5. 完整Transformer架构
- **文件**: `src/model.py`
- **Encoder**: N层编码器堆叠
  - Multi-Head Self-Attention
  - Position-wise FFN
  - 残差连接 + LayerNorm
- **Decoder**: N层解码器堆叠
  - Masked Multi-Head Self-Attention
  - Multi-Head Cross-Attention
  - Position-wise FFN
  - 残差连接 + LayerNorm

## 🚀 快速开始

### 环境要求

- Python 3.8+
- PyTorch 2.0+
- CUDA 11.0+ (如果使用GPU)
- 推荐硬件: 
  - GPU: NVIDIA RTX 2060 及以上（至少6GB显存）
  - CPU: 4核心及以上
  - 内存: 16GB及以上

### 安装依赖

```bash
# 安装所需Python包
pip install -r requirements.txt

# 登录Hugging Face账号（用于下载数据集）
hf auth login
```

**注意**: 如果没有Hugging Face账号，请先访问 https://huggingface.co/ 注册。

### 训练模型

#### Windows系统:
```bash
# 运行基础训练
scripts\run.bat

# 运行消融实验
scripts\run_ablation.bat
```

#### Linux/Mac系统:
```bash
# 运行基础训练
bash scripts/run.sh

# 运行消融实验
bash scripts/run_ablation.sh
```

### 完整命令行参数

```bash
python train.py \
    --version 3.0.0                  # CNN/DailyMail 数据集版本
    --max_samples 10000              # 最大样本数
    --max_vocab_size 10000           # 最大词汇表大小
    --d_model 256                    # 模型维度
    --num_heads 8                    # 注意力头数
    --num_encoder_layers 3           # 编码器层数
    --num_decoder_layers 3           # 解码器层数
    --d_ff 1024                      # FFN隐藏层维度
    --dropout 0.1                    # Dropout概率
    --activation relu                # 激活函数 (relu/gelu)
    --batch_size 64                  # 批大小
    --num_epochs 30                  # 训练轮数
    --learning_rate 0.0001           # 初始学习率
    --warmup_steps 4000              # Warmup步数
    --clip_grad 1.0                  # 梯度裁剪阈值
    --seed 42                        # 随机种子（保证可重复性）
    --save_dir checkpoints           # 模型保存目录
    --save_interval 5                # 保存间隔（epoch）
    --device cuda                    # 训练设备 (cuda/cpu)
```

**重现实验的完整命令**（包含随机种子）:
```bash
python train.py --seed 42 --version 3.0.0 --max_samples 10000 --d_model 256 --num_heads 8 --num_encoder_layers 3 --num_decoder_layers 3 --d_ff 1024 --batch_size 64 --num_epochs 30 --learning_rate 0.0001 --warmup_steps 4000 --device cuda
```

## 📊 实验内容

### 1. 基础训练

在 CNN/DailyMail 文本摘要数据集上训练完整的 Transformer 模型（Encoder + Decoder）。

**训练配置**:
- 数据集: CNN/DailyMail (abisee/cnn_dailymail v3.0.0)
- 任务类型: 文本摘要 (article → highlights)
- 训练样本: 10,000
- 词汇表大小: 10,000
- 模型维度: 256
- 注意力头数: 8
- 编码器/解码器层数: 3
- FFN维度: 1024
- Batch Size: 64
- 学习率: 0.0001
- Warmup Steps: 4000

**评估指标**:
- Cross-Entropy Loss
- Perplexity (PPL)

### 2. 消融实验

测试不同组件对模型性能的影响:

| 实验名称 | 变化内容 | 目的 |
|---------|---------|------|
| baseline | 完整配置 | 基准性能 |
| fewer_heads | 注意力头数: 8→4 | 测试多头注意力的作用 |
| fewer_layers | 层数: 3→2 | 测试模型深度的影响 |
| smaller_ffn | FFN维度: 1024→512 | 测试FFN容量的影响 |
| higher_dropout | Dropout: 0.1→0.3 | 测试正则化强度 |
| gelu_activation | 激活函数: ReLU→GELU | 测试激活函数的影响 |

## 📈 结果展示

训练完成后，会在 `results/` 目录下生成以下文件：

1. **training_curves.png**: 训练和验证的Loss/Perplexity曲线
2. **training_history.json**: 详细的训练历史数据
3. **test_results.json**: 测试集上的最终性能
4. **ablation_comparison.png**: 消融实验的对比图表
5. **ablation_results.json**: 消融实验的详细结果

### 预期结果

- **Loss**: 训练过程中Loss应持续下降
- **Perplexity**: 在小规模数据集上，最终PPL预计在20-50之间
- **消融实验**: 不同配置会显示出明显的性能差异

## 🔬 技术细节

### 数据处理
- **数据集**: CNN/DailyMail (abisee/cnn_dailymail v3.0.0)
- **任务**: 文本摘要 (article → highlights)
- 使用 Hugging Face Datasets 加载数据
- 简单的空格分词
- 动态padding（每个batch内部padding到最大长度）
- 添加特殊token: `<PAD>`, `<UNK>`, `<BOS>`, `<EOS>`

### 训练策略
- **优化器**: Adam (β1=0.9, β2=0.98, ε=1e-9)
- **学习率调度**: Warmup + 衰减策略（参考原论文）
  ```
  lr = d_model^(-0.5) * min(step^(-0.5), step * warmup_steps^(-1.5))
  ```
- **梯度裁剪**: 最大梯度范数为1.0
- **正则化**: Dropout (0.1), Label Smoothing
- **初始化**: Xavier均匀初始化

### Mask机制
- **Padding Mask**: 忽略padding token的注意力
- **Look-ahead Mask**: 解码器中防止看到未来token

## 📝 代码说明

### 关键实现片段

#### 1. Multi-Head Attention核心代码

```python
# 计算注意力分数
attention_scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)

# 应用mask
if mask is not None:
    attention_scores = attention_scores.masked_fill(mask == 0, -1e9)

# Softmax归一化
attention_weights = F.softmax(attention_scores, dim=-1)

# 加权求和
context = torch.matmul(attention_weights, V)
```

#### 2. 残差连接与LayerNorm

```python
# 注意力子层
attn_output, _ = self.self_attention(x, x, x, mask)
x = self.norm1(x + self.dropout(attn_output))

# FFN子层
ff_output = self.feed_forward(x)
x = self.norm2(x + self.dropout(ff_output))
```

#### 3. 位置编码

```python
position = torch.arange(0, max_len).unsqueeze(1)
div_term = torch.exp(torch.arange(0, d_model, 2) * 
                     (-math.log(10000.0) / d_model))

pe[:, 0::2] = torch.sin(position * div_term)
pe[:, 1::2] = torch.cos(position * div_term)
```


