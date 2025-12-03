#!/bin/bash
# PreciseBugs SFT数据生成 - 使用空闲GPU 4-7
# 训练集: 4482 样本 (漏洞910, 安全3572)
# 验证集: 560 样本
# 测试集: 560 样本

INPUT_DIR="/home/qianxu/PO4Vul/Data/preciseBugs"
OUTPUT_DIR="/home/qianxu/PO4Vul/Data/PreciseBugs_SFT"
SCRIPT="/home/qianxu/PO4Vul/scripts/precisebugs_generate_sft.py"

# 创建输出目录
mkdir -p $OUTPUT_DIR

# 清理旧的输出文件
rm -f $OUTPUT_DIR/train_gpu*.json $OUTPUT_DIR/log_gpu*.txt

# 训练集 4482 样本，分给4个空闲GPU (4-7)
# GPU 4: 0-1120 (1120个)
# GPU 5: 1120-2241 (1121个)
# GPU 6: 2241-3361 (1120个)
# GPU 7: 3361-4482 (1121个)

echo "Starting GPU 4: train [0:1120]"
CUDA_VISIBLE_DEVICES=4 nohup conda run -n povul python $SCRIPT \
    --input_csv $INPUT_DIR/train.csv \
    --output $OUTPUT_DIR/train_gpu4.json \
    --start_idx 0 \
    --end_idx 1120 \
    --gpu_id 4 \
    --load_in_4bit \
    --save_every 20 > $OUTPUT_DIR/log_gpu4.txt 2>&1 &

echo "Starting GPU 5: train [1120:2241]"
CUDA_VISIBLE_DEVICES=5 nohup conda run -n povul python $SCRIPT \
    --input_csv $INPUT_DIR/train.csv \
    --output $OUTPUT_DIR/train_gpu5.json \
    --start_idx 1120 \
    --end_idx 2241 \
    --gpu_id 5 \
    --load_in_4bit \
    --save_every 20 > $OUTPUT_DIR/log_gpu5.txt 2>&1 &

echo "Starting GPU 6: train [2241:3361]"
CUDA_VISIBLE_DEVICES=6 nohup conda run -n povul python $SCRIPT \
    --input_csv $INPUT_DIR/train.csv \
    --output $OUTPUT_DIR/train_gpu6.json \
    --start_idx 2241 \
    --end_idx 3361 \
    --gpu_id 6 \
    --load_in_4bit \
    --save_every 20 > $OUTPUT_DIR/log_gpu6.txt 2>&1 &

echo "Starting GPU 7: train [3361:4482]"
CUDA_VISIBLE_DEVICES=7 nohup conda run -n povul python $SCRIPT \
    --input_csv $INPUT_DIR/train.csv \
    --output $OUTPUT_DIR/train_gpu7.json \
    --start_idx 3361 \
    --end_idx 4482 \
    --gpu_id 7 \
    --load_in_4bit \
    --save_every 20 > $OUTPUT_DIR/log_gpu7.txt 2>&1 &

echo ""
echo "All 4 GPU processes started for PreciseBugs (using GPU 4-7)!"
echo "Monitor with: watch -n 30 'nvidia-smi; ls -la $OUTPUT_DIR/*.json'"
echo ""
echo "After train completion, run val and test separately."
