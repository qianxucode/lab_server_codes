#!/bin/bash
# BigVul reasoning生成后台运行脚本
# 使用方法: nohup bash run_bigvul_reasoning_background.sh > bigvul_reasoning.log 2>&1 &

set -e

CONDA_ENV="povul"
PROJECT_DIR="/home/qianxu/PO4Vul"
BIGVUL_SPLIT_DIR="$PROJECT_DIR/Data/BigVul_Split"
OUTPUT_DIR="$PROJECT_DIR/Data/BigVul_SFT"
MODEL_PATH="$PROJECT_DIR/Model/Qwen2.5-Coder-32B-Instruct/Qwen/Qwen2___5-Coder-32B-Instruct"

# 使用GPU 0（4-bit量化）
export CUDA_VISIBLE_DEVICES="0"

mkdir -p "$OUTPUT_DIR"

echo "========================================"
echo "BigVul Reasoning Generation (Background)"
echo "Started at: $(date)"
echo "========================================"
echo "Model: $MODEL_PATH"
echo "GPU: $CUDA_VISIBLE_DEVICES"
echo "========================================"

# 生成训练集reasoning
echo "Processing training set..."
conda run -n $CONDA_ENV python "$PROJECT_DIR/scripts/bigvul_generate_reasoning_transformers.py" \
    --input "$BIGVUL_SPLIT_DIR/bigvul_train.jsonl" \
    --output "$OUTPUT_DIR/bigvul_train_sft.json" \
    --model_path "$MODEL_PATH" \
    --save_every 100 \
    --load_in_4bit

echo "Training set done at: $(date)"

# 生成验证集reasoning
echo "Processing validation set..."
conda run -n $CONDA_ENV python "$PROJECT_DIR/scripts/bigvul_generate_reasoning_transformers.py" \
    --input "$BIGVUL_SPLIT_DIR/bigvul_valid.jsonl" \
    --output "$OUTPUT_DIR/bigvul_valid_sft.json" \
    --model_path "$MODEL_PATH" \
    --save_every 50 \
    --load_in_4bit

echo "Validation set done at: $(date)"

# 生成测试集reasoning
echo "Processing test set..."
conda run -n $CONDA_ENV python "$PROJECT_DIR/scripts/bigvul_generate_reasoning_transformers.py" \
    --input "$BIGVUL_SPLIT_DIR/bigvul_test.jsonl" \
    --output "$OUTPUT_DIR/bigvul_test_sft.json" \
    --model_path "$MODEL_PATH" \
    --save_every 50 \
    --load_in_4bit

echo "========================================"
echo "All done at: $(date)"
echo "========================================"
echo "Output files:"
ls -lh "$OUTPUT_DIR/"
