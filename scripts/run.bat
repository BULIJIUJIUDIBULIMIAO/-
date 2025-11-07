@echo off
REM Transformer 模型训练脚本 - CNN/DailyMail 数据集 (Windows版本)

echo === Transformer Model Training on CNN/DailyMail ===
echo 开始训练Transformer模型...

python train.py ^
    --version 3.0.0 ^
    --max_samples 10000 ^
    --max_vocab_size 10000 ^
    --d_model 256 ^
    --num_heads 8 ^
    --num_encoder_layers 3 ^
    --num_decoder_layers 3 ^
    --d_ff 1024 ^
    --dropout 0.1 ^
    --activation relu ^
    --batch_size 64 ^
    --num_epochs 30 ^
    --learning_rate 0.0001 ^
    --warmup_steps 4000 ^
    --clip_grad 1.0 ^
    --seed 42 ^
    --save_dir checkpoints ^
    --save_interval 5 ^
    --device cuda

echo 训练完成！
pause

