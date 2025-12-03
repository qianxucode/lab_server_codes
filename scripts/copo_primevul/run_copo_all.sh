#!/bin/bash
# PrimeVul COPO 完整4轮自动化脚本

set -e
cd /home/qianxu/PO4Vul
source ~/miniconda3/etc/profile.d/conda.sh
conda activate povul

GPUS="6,8,9"

echo "========================================"
echo "PrimeVul COPO 开始"
echo "使用GPU: ${GPUS}"
echo "========================================"

# 准备验证数据
echo ">>> 准备验证数据..."
python scripts/copo_primevul/prepare_valid_data.py

for ROUND in 1 2 3 4; do
    echo "========================================"
    echo "开始 COPO Round ${ROUND}"
    echo "========================================"
    
    # 确定使用的adapter路径
    if [ $ROUND -eq 1 ]; then
        ADAPTER_PATH="saves/llama3.1_vul/lora/sft_primevul"
    else
        PREV_ROUND=$((ROUND - 1))
        ADAPTER_PATH="saves/llama3.1_vul/lora/ipo_primevul_v${PREV_ROUND}"
    fi
    
    echo "使用模型: ${ADAPTER_PATH}"
    
    # Step 1: 推理
    echo ">>> Step 1: 推理..."
    mkdir -p Data/PrimeVul_COPO/output_v${ROUND}
    CUDA_VISIBLE_DEVICES=${GPUS} python scripts/copo_primevul/step1_inference.py \
        --adapter_path ${ADAPTER_PATH} \
        --data_path Data/PrimeVul_COPO/primevul_valid_copo.jsonl \
        --output_file Data/PrimeVul_COPO/output_v${ROUND}/inference_v${ROUND}.jsonl \
        --round ${ROUND}
    
    # Step 2: 计算准确率
    echo ">>> Step 2: 计算CWE类别准确率..."
    python scripts/copo_primevul/step2_calc_accuracy.py \
        --input_file Data/PrimeVul_COPO/output_v${ROUND}/inference_v${ROUND}.jsonl \
        --output_dir Data/PrimeVul_COPO/output_v${ROUND} \
        --round ${ROUND}
    
    # Step 3: 生成DPO数据
    echo ">>> Step 3: 生成DPO数据..."
    python scripts/copo_primevul/step3_gen_dpo.py \
        --sft_data Data/Data/explain_data_train_2_output_all.json \
        --category_acc_file Data/PrimeVul_COPO/output_v${ROUND}/category_acc_v${ROUND}.json \
        --output_file Data/PrimeVul_COPO/primevul_dpo_v${ROUND}.json \
        --round ${ROUND}
    
    # 更新dataset_info.json添加新的DPO数据集
    python3 << PYEOF
import json
with open('Data/Data/dataset_info.json', 'r') as f:
    info = json.load(f)
info[f'primevul_train_dpo_copo_v${ROUND}'] = {
    "file_name": f"../PrimeVul_COPO/primevul_dpo_v${ROUND}.json",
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
print(f"已添加 primevul_train_dpo_copo_v${ROUND} 到 dataset_info.json")
PYEOF
    
    # 创建IPO配置文件
    echo ">>> 创建IPO配置..."
    cat > Src/LLM/IPO/llama3.1_lora_ipo_primevul_v${ROUND}.yaml << EOF
### Llama-3.1-8B LoRA IPO Configuration for PrimeVul COPO Round ${ROUND}

### model
model_name_or_path: /home/qianxu/PO4Vul/Model/Llama-3.1-8B-Instruct/LLM-Research/Meta-Llama-3___1-8B-Instruct
adapter_name_or_path: ${ADAPTER_PATH}
flash_attn: fa2

### method
stage: dpo
do_train: true
finetuning_type: lora
lora_target: all
pref_beta: 0.1
pref_loss: ipo

### dataset
dataset: primevul_train_dpo_copo_v${ROUND}
dataset_dir: /home/qianxu/PO4Vul/Data/Data
template: llama3
cutoff_len: 512
max_samples: 50000
overwrite_cache: true
preprocessing_num_workers: 16

### output
output_dir: saves/llama3.1_vul/lora/ipo_primevul_v${ROUND}
logging_steps: 10
save_steps: 500
plot_loss: true
overwrite_output_dir: true

### train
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

### eval
val_size: 0.05
per_device_eval_batch_size: 1
eval_strategy: steps
eval_steps: 500
EOF
    
    # Step 4: IPO训练
    echo ">>> Step 4: IPO训练..."
    CUDA_VISIBLE_DEVICES=${GPUS} llamafactory-cli train Src/LLM/IPO/llama3.1_lora_ipo_primevul_v${ROUND}.yaml
    
    echo "========================================"
    echo "COPO Round ${ROUND} 完成！"
    echo "========================================"
done

echo ""
echo "========================================"
echo "全部4轮 PrimeVul COPO 已完成！"
echo "最终模型: saves/llama3.1_vul/lora/ipo_primevul_v4"
echo "========================================"
