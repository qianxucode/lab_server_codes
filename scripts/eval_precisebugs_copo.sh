#!/bin/bash
# 评估 PreciseBugs COPO v4 模型

cd /home/qianxu/PO4Vul
source ~/miniconda3/etc/profile.d/conda.sh
conda activate povul

GPUS="0,1,2,3"
MODEL_PATH="saves/llama3.1_vul/lora/ipo_precisebugs_v4"
TEST_FILE="Data/TestSets/precisebugs_test.jsonl"
OUTPUT_FILE="results/precisebugs_copo_v4_output.jsonl"

echo "========================================"
echo "评估 Llama-PreciseBugs COPO v4"
echo "模型: ${MODEL_PATH}"
echo "测试集: ${TEST_FILE}"
echo "========================================"

# Step 1: 推理
echo ">>> Step 1: 推理..."
CUDA_VISIBLE_DEVICES=${GPUS} python scripts/copo_precisebugs/step1_inference.py \
    --adapter_path ${MODEL_PATH} \
    --data_path ${TEST_FILE} \
    --output_file ${OUTPUT_FILE}

# Step 2: 计算指标
echo ""
echo ">>> Step 2: 计算评估指标..."
python Src/Eval/cal_vd_score_cot.py --test_file ${OUTPUT_FILE}

echo ""
echo "========================================"
echo "评估完成！"
echo "========================================"
