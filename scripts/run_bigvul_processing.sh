#!/bin/bash
# BigVul数据处理完整流程脚本
# 使用povul环境

set -e

# 配置
CONDA_ENV="povul"
PROJECT_DIR="/home/qianxu/PO4Vul"
DATA_DIR="$PROJECT_DIR/Data"
BIGVUL_SPLIT_DIR="$DATA_DIR/BigVul_Split"
OUTPUT_DIR="$DATA_DIR/BigVul_SFT"
MODEL_PATH="$PROJECT_DIR/Model/Qwen2.5-Coder-32B-Instruct/Qwen/Qwen2___5-Coder-32B-Instruct"

# GPU配置（避开正在使用的GPU）
# 根据nvidia-smi，GPU 0和5空闲
# 使用4-bit量化，单卡即可运行32B模型
export CUDA_VISIBLE_DEVICES="0"

echo "========================================"
echo "BigVul数据处理流程"
echo "========================================"
echo "Conda环境: $CONDA_ENV"
echo "项目目录: $PROJECT_DIR"
echo "模型路径: $MODEL_PATH"
echo "使用GPU: $CUDA_VISIBLE_DEVICES"
echo "========================================"

# 创建输出目录
mkdir -p "$BIGVUL_SPLIT_DIR"
mkdir -p "$OUTPUT_DIR"

# Step 1: 划分数据集
echo ""
echo "Step 1: 划分BigVul数据集..."
echo "========================================"

if [ ! -f "$BIGVUL_SPLIT_DIR/bigvul_train.jsonl" ]; then
    conda run -n $CONDA_ENV python "$PROJECT_DIR/scripts/bigvul_split_dataset.py" \
        --input "$DATA_DIR/BigVul/MSR_data_cleaned.csv" \
        --output_dir "$BIGVUL_SPLIT_DIR" \
        --train_ratio 0.8 \
        --valid_ratio 0.1 \
        --seed 42
else
    echo "数据集已划分，跳过..."
    echo "Train: $(wc -l < $BIGVUL_SPLIT_DIR/bigvul_train.jsonl) samples"
    echo "Valid: $(wc -l < $BIGVUL_SPLIT_DIR/bigvul_valid.jsonl) samples"
    echo "Test: $(wc -l < $BIGVUL_SPLIT_DIR/bigvul_test.jsonl) samples"
fi

# Step 2: 为训练集生成reasoning
echo ""
echo "Step 2: 使用Qwen2.5-Coder-32B生成reasoning..."
echo "========================================"

# 检查模型是否存在
if [ ! -d "$MODEL_PATH" ]; then
    echo "Error: 模型不存在于 $MODEL_PATH"
    exit 1
fi

# 处理训练集
OUTPUT_FILE="$OUTPUT_DIR/bigvul_train_sft.json"

if [ ! -f "$OUTPUT_FILE" ]; then
    echo "开始处理训练集..."
    echo "这可能需要很长时间（约每分钟10-20个样本）"
    echo "输出文件: $OUTPUT_FILE"
    
    # 先用少量样本测试
    echo ""
    echo "首先用10个样本测试（4-bit量化）..."
    conda run -n $CONDA_ENV python "$PROJECT_DIR/scripts/bigvul_generate_reasoning_transformers.py" \
        --input "$BIGVUL_SPLIT_DIR/bigvul_train.jsonl" \
        --output "$OUTPUT_DIR/bigvul_train_sft_test.json" \
        --model_path "$MODEL_PATH" \
        --max_samples 10 \
        --save_every 5 \
        --load_in_4bit
    
    echo ""
    echo "测试完成！检查输出文件:"
    echo "$OUTPUT_DIR/bigvul_train_sft_test.json"
    
    # 询问是否继续
    read -p "测试成功？是否继续处理全部数据? (y/n): " continue_full
    
    if [ "$continue_full" = "y" ]; then
        echo "开始处理全部训练数据（4-bit量化）..."
        conda run -n $CONDA_ENV python "$PROJECT_DIR/scripts/bigvul_generate_reasoning_transformers.py" \
            --input "$BIGVUL_SPLIT_DIR/bigvul_train.jsonl" \
            --output "$OUTPUT_FILE" \
            --model_path "$MODEL_PATH" \
            --save_every 100 \
            --load_in_4bit
    fi
else
    echo "训练集SFT数据已存在，跳过..."
fi

echo ""
echo "========================================"
echo "处理完成！"
echo "========================================"
echo "输出文件位置:"
echo "  - 划分数据: $BIGVUL_SPLIT_DIR/"
echo "  - SFT数据: $OUTPUT_DIR/"
