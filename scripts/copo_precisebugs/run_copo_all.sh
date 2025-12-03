#!/bin/bash
# PreciseBugs COPO 完整4轮自动化脚本

set -e
cd /home/qianxu/PO4Vul
source ~/miniconda3/etc/profile.d/conda.sh
conda activate povul

GPUS="0,1,2,3"

echo "========================================"
echo "PreciseBugs COPO 开始"
echo "使用GPU: ${GPUS}"
echo "========================================"

# 准备验证数据
echo ">>> 准备验证数据..."
python scripts/copo_precisebugs/prepare_valid_data.py

for ROUND in 1 2 3 4; do
    echo "========================================"
    echo "开始 COPO Round ${ROUND}"
    echo "========================================"
    
    # 确定使用的adapter路径
    if [ $ROUND -eq 1 ]; then
        ADAPTER_PATH="saves/llama3.1_vul/lora/sft_precisebugs"
    else
        PREV_ROUND=$((ROUND - 1))
        ADAPTER_PATH="saves/llama3.1_vul/lora/ipo_precisebugs_v${PREV_ROUND}"
    fi
    
    # 检查上一轮模型是否存在
    if [ ! -f "${ADAPTER_PATH}/adapter_model.safetensors" ]; then
        echo "错误: 上一轮模型不存在 ${ADAPTER_PATH}"
        exit 1
    fi
    
    echo "使用模型: ${ADAPTER_PATH}"
    
    # 检查当前轮次是否已完成
    if [ -f "saves/llama3.1_vul/lora/ipo_precisebugs_v${ROUND}/adapter_model.safetensors" ]; then
        echo "Round ${ROUND} 已完成，跳过..."
        continue
    fi
    
    # Step 1: 推理
    echo ">>> Step 1: 推理..."
    mkdir -p Data/PreciseBugs_COPO/output_v${ROUND}
    CUDA_VISIBLE_DEVICES=${GPUS} python scripts/copo_precisebugs/step1_inference.py \
        --adapter_path ${ADAPTER_PATH} \
        --data_path Data/PreciseBugs_COPO/precisebugs_valid_copo.jsonl \
        --output_file Data/PreciseBugs_COPO/output_v${ROUND}/inference_v${ROUND}.jsonl \
        --round ${ROUND} || { echo "Step 1 失败"; exit 1; }
    
    # Step 2: 计算准确率
    echo ">>> Step 2: 计算准确率..."
    python scripts/copo_precisebugs/step2_calc_accuracy.py \
        --input_file Data/PreciseBugs_COPO/output_v${ROUND}/inference_v${ROUND}.jsonl \
        --output_dir Data/PreciseBugs_COPO/output_v${ROUND} \
        --round ${ROUND} || { echo "Step 2 失败"; exit 1; }
    
    # Step 3: 生成DPO数据
    echo ">>> Step 3: 生成DPO数据..."
    python scripts/copo_precisebugs/step3_gen_dpo.py \
        --sft_data Data/PreciseBugs_SFT/precisebugs_train_sft.json \
        --category_acc_file Data/PreciseBugs_COPO/output_v${ROUND}/category_acc_v${ROUND}.json \
        --output_file Data/PreciseBugs_COPO/precisebugs_dpo_v${ROUND}.json \
        --round ${ROUND} || { echo "Step 3 失败"; exit 1; }
    
    # 更新dataset_info.json
    python3 << PYEOF
import json
with open('Data/Data/dataset_info.json', 'r') as f:
    info = json.load(f)
info[f'precisebugs_train_dpo_v${ROUND}'] = {
    "file_name": f"../PreciseBugs_COPO/precisebugs_dpo_v${ROUND}.json",
    "ranking": True,
    "formatting": "sharegpt",
    "columns": {
        "messages": "conversations",
        "chosen": "chosen",
        "rejected": "rejected"
    }
}
with open('Data/Data/dataset_info.json', 'w') as f:
    json.dump(info, f, indent=2)
print(f"已添加 precisebugs_train_dpo_v${ROUND} 到 dataset_info.json")
PYEOF
    
    # 创建IPO配置文件
    echo ">>> 创建IPO配置..."
    cat > Src/LLM/IPO/llama3.1_lora_ipo_precisebugs_v${ROUND}.yaml << EOF
### Llama-3.1-8B LoRA IPO for PreciseBugs COPO Round ${ROUND}
model_name_or_path: /home/qianxu/PO4Vul/Model/Llama-3.1-8B-Instruct/LLM-Research/Meta-Llama-3___1-8B-Instruct
adapter_name_or_path: ${ADAPTER_PATH}
flash_attn: fa2
stage: dpo
do_train: true
finetuning_type: lora
lora_target: all
pref_beta: 0.1
pref_loss: ipo
dataset: precisebugs_train_dpo_v${ROUND}
dataset_dir: /home/qianxu/PO4Vul/Data/Data
template: llama3
cutoff_len: 512
max_samples: 50000
overwrite_cache: true
preprocessing_num_workers: 16
output_dir: saves/llama3.1_vul/lora/ipo_precisebugs_v${ROUND}
logging_steps: 10
save_steps: 500
plot_loss: true
overwrite_output_dir: true
per_device_train_batch_size: 1
gradient_accumulation_steps: 8
gradient_checkpointing: true
learning_rate: 5.0e-6
num_train_epochs: 3.0
lr_scheduler_type: cosine
warmup_ratio: 0.1
bf16: true
ddp_timeout: 180000000
ddp_find_unused_parameters: false
val_size: 0.05
per_device_eval_batch_size: 1
eval_strategy: steps
eval_steps: 500
EOF
    
    # Step 4: IPO训练
    echo ">>> Step 4: IPO训练..."
    CUDA_VISIBLE_DEVICES=${GPUS} llamafactory-cli train Src/LLM/IPO/llama3.1_lora_ipo_precisebugs_v${ROUND}.yaml \
        || { echo "Step 4 失败"; exit 1; }
    
    echo "========================================"
    echo "COPO Round ${ROUND} 完成！"
    echo "========================================"
done

echo ""
echo "========================================"
echo "全部4轮 PreciseBugs COPO 已完成！"
echo "最终模型: saves/llama3.1_vul/lora/ipo_precisebugs_v4"
echo "========================================"
