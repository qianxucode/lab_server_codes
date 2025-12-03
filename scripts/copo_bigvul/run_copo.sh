#!/bin/bash
# BigVul COPO 执行脚本
# 用法: bash run_copo.sh <round> <gpus>
# 例如: bash run_copo.sh 1 0,1,2,3,6

ROUND=${1:-1}
GPUS=${2:-"0,1,2,3,6"}

echo "=========================================="
echo "BigVul COPO Round $ROUND"
echo "Using GPUs: $GPUS"
echo "=========================================="

cd /home/qianxu/PO4Vul

# 设置路径
COPO_DIR="Data/BigVul_COPO"
OUTPUT_DIR="$COPO_DIR/output_v$ROUND"
mkdir -p $OUTPUT_DIR

# 确定adapter路径
if [ $ROUND -eq 1 ]; then
    ADAPTER_PATH="saves/llama3.1_vul/lora/sft"
else
    PREV_ROUND=$((ROUND - 1))
    ADAPTER_PATH="saves/llama3.1_vul/lora/ipo_bigvul_v$PREV_ROUND"
fi

echo "Using adapter: $ADAPTER_PATH"

# Step 0: 准备验证数据 (只需执行一次)
if [ ! -f "$COPO_DIR/bigvul_valid_copo.jsonl" ]; then
    echo ""
    echo "Step 0: 准备验证数据..."
    python scripts/copo_bigvul/prepare_valid_data.py
fi

# Step 1: 推理
echo ""
echo "Step 1: 模型推理..."
CUDA_VISIBLE_DEVICES=$GPUS python scripts/copo_bigvul/step1_inference.py \
    --adapter_path $ADAPTER_PATH \
    --data_path $COPO_DIR/bigvul_valid_copo.jsonl \
    --output_file $OUTPUT_DIR/inference_v$ROUND.jsonl \
    --round $ROUND

# Step 2: 计算类别准确率
echo ""
echo "Step 2: 计算CWE类别准确率..."
python scripts/copo_bigvul/step2_calc_accuracy.py \
    --input_file $OUTPUT_DIR/inference_v$ROUND.jsonl \
    --output_dir $OUTPUT_DIR \
    --round $ROUND

# Step 3: 生成DPO数据
echo ""
echo "Step 3: 生成DPO数据..."
PREV_DPO=""
if [ $ROUND -gt 1 ]; then
    PREV_ROUND=$((ROUND - 1))
    PREV_DPO="--prev_dpo_file Data/BigVul_COPO/bigvul_dpo_v$PREV_ROUND.json"
fi

python scripts/copo_bigvul/step3_gen_dpo.py \
    --sft_data Data/BigVul_SFT/bigvul_train_sft.json \
    --category_acc_file $OUTPUT_DIR/category_acc_v$ROUND.json \
    --output_file Data/BigVul_COPO/bigvul_dpo_v$ROUND.json \
    $PREV_DPO \
    --round $ROUND

echo ""
echo "=========================================="
echo "COPO Round $ROUND 数据准备完成!"
echo "DPO数据: Data/BigVul_COPO/bigvul_dpo_v$ROUND.json"
echo ""
echo "下一步: 运行IPO训练"
echo "CUDA_VISIBLE_DEVICES=$GPUS llamafactory-cli train Src/LLM/IPO/llama3.1_lora_ipo_bigvul_v$ROUND.yaml"
echo "=========================================="
