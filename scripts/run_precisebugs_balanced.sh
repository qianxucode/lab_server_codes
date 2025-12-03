#!/bin/bash
# PreciseBugs SFT数据生成 - 1:1平衡版本
# 漏洞样本: 910 (全部)
# 安全样本: 910 (从3572中采样)
# 使用GPU 4,6,7,8

INPUT_CSV="/home/qianxu/PO4Vul/Data/preciseBugs/train.csv"
OUTPUT_DIR="/home/qianxu/PO4Vul/Data/PreciseBugs_SFT"
SCRIPT="/home/qianxu/PO4Vul/scripts/precisebugs_generate_sft_balanced.py"

# 创建输出目录
mkdir -p $OUTPUT_DIR

# 清理旧文件
rm -f $OUTPUT_DIR/*.json $OUTPUT_DIR/*.txt

echo "=============================================="
echo "PreciseBugs SFT数据生成 (1:1平衡)"
echo "漏洞: 910, 安全: 910 (采样)"
echo "=============================================="

# GPU 4: 漏洞样本 0-455
echo "Starting GPU 4: vul [0:455]"
CUDA_VISIBLE_DEVICES=4 nohup conda run -n povul python $SCRIPT \
    --input_csv $INPUT_CSV \
    --output $OUTPUT_DIR/vul_gpu4.json \
    --sample_type vul \
    --start_idx 0 \
    --end_idx 455 \
    --gpu_id 4 \
    --load_in_4bit \
    --save_every 20 > $OUTPUT_DIR/log_gpu4.txt 2>&1 &

# GPU 6: 漏洞样本 455-910
echo "Starting GPU 6: vul [455:910]"
CUDA_VISIBLE_DEVICES=6 nohup conda run -n povul python $SCRIPT \
    --input_csv $INPUT_CSV \
    --output $OUTPUT_DIR/vul_gpu6.json \
    --sample_type vul \
    --start_idx 455 \
    --end_idx 910 \
    --gpu_id 6 \
    --load_in_4bit \
    --save_every 20 > $OUTPUT_DIR/log_gpu6.txt 2>&1 &

# GPU 7: 安全样本 0-455 (不需要LLM，快速)
echo "Starting GPU 7: safe [0:455]"
CUDA_VISIBLE_DEVICES=7 nohup conda run -n povul python $SCRIPT \
    --input_csv $INPUT_CSV \
    --output $OUTPUT_DIR/safe_gpu7.json \
    --sample_type safe \
    --start_idx 0 \
    --end_idx 455 \
    --gpu_id 7 \
    --save_every 50 > $OUTPUT_DIR/log_gpu7.txt 2>&1 &

# GPU 8: 安全样本 455-910 (不需要LLM，快速)
echo "Starting GPU 8: safe [455:910]"
CUDA_VISIBLE_DEVICES=8 nohup conda run -n povul python $SCRIPT \
    --input_csv $INPUT_CSV \
    --output $OUTPUT_DIR/safe_gpu8.json \
    --sample_type safe \
    --start_idx 455 \
    --end_idx 910 \
    --gpu_id 8 \
    --save_every 50 > $OUTPUT_DIR/log_gpu8.txt 2>&1 &

echo ""
echo "All 4 GPU processes started!"
echo "  GPU 4,6: 漏洞样本 (需要LLM分析)"
echo "  GPU 7,8: 安全样本 (模板生成，快速)"
echo ""
echo "Monitor: watch -n 30 'ls -la $OUTPUT_DIR/*.json'"
echo "Merge: python /home/qianxu/PO4Vul/scripts/merge_precisebugs_balanced.py"
