@echo off
REM 消融实验脚本 (Windows版本)

echo === Ablation Study ===
echo 开始运行消融实验...

python ablation_study.py

echo 消融实验完成！
echo 结果已保存到 results/ 目录
pause

