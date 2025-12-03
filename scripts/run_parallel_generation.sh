#!/bin/bash
# 四GPU并行生成BigVul SFT数据
# 已完成: 1400个配对样本
# 配对总数: 8704, 剩余: 7304
# 非配对漏洞: 1305
# 非配对安全: 2436

INPUT_DIR="/home/qianxu/PO4Vul/Data/BigVul_Split"
OUTPUT_DIR="/home/qianxu/PO4Vul/Data/BigVul_SFT"
SCRIPT="/home/qianxu/PO4Vul/scripts/bigvul_v3_parallel_v2.py"

# 清理旧的输出文件
rm -f $OUTPUT_DIR/paired_gpu*.json $OUTPUT_DIR/log_gpu*.txt

# GPU 0: 配对样本 1400-3226 (1826个)
echo "Starting GPU 0: paired [1400:3226]"
CUDA_VISIBLE_DEVICES=0 nohup conda run -n povul python $SCRIPT \
    --input_dir $INPUT_DIR \
    --output $OUTPUT_DIR/paired_gpu0.json \
    --sample_type paired \
    --start_idx 1400 \
    --end_idx 3226 \
    --gpu_id 0 \
    --load_in_4bit \
    --save_every 20 \
    > $OUTPUT_DIR/log_gpu0.txt 2>&1 &

# GPU 1: 配对样本 3226-5052 (1826个)
echo "Starting GPU 1: paired [3226:5052]"
CUDA_VISIBLE_DEVICES=1 nohup conda run -n povul python $SCRIPT \
    --input_dir $INPUT_DIR \
    --output $OUTPUT_DIR/paired_gpu1.json \
    --sample_type paired \
    --start_idx 3226 \
    --end_idx 5052 \
    --gpu_id 1 \
    --load_in_4bit \
    --save_every 20 \
    > $OUTPUT_DIR/log_gpu1.txt 2>&1 &

# GPU 2: 配对样本 5052-6878 (1826个)
echo "Starting GPU 2: paired [5052:6878]"
CUDA_VISIBLE_DEVICES=2 nohup conda run -n povul python $SCRIPT \
    --input_dir $INPUT_DIR \
    --output $OUTPUT_DIR/paired_gpu2.json \
    --sample_type paired \
    --start_idx 5052 \
    --end_idx 6878 \
    --gpu_id 2 \
    --load_in_4bit \
    --save_every 20 \
    > $OUTPUT_DIR/log_gpu2.txt 2>&1 &

# GPU 3: 配对样本 6878-8704 (1826个)
echo "Starting GPU 3: paired [6878:8704]"
CUDA_VISIBLE_DEVICES=3 nohup conda run -n povul python $SCRIPT \
    --input_dir $INPUT_DIR \
    --output $OUTPUT_DIR/paired_gpu3.json \
    --sample_type paired \
    --start_idx 6878 \
    --end_idx 8704 \
    --gpu_id 3 \
    --load_in_4bit \
    --save_every 20 \
    > $OUTPUT_DIR/log_gpu3.txt 2>&1 &

echo ""
echo "All 4 GPU processes started!"
echo "Monitor with: watch -n 30 'nvidia-smi; ls -la $OUTPUT_DIR/*.json'"
echo ""
echo "After completion, run: python /home/qianxu/PO4Vul/scripts/merge_parallel_results.py"
