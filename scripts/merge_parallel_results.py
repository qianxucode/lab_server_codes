#!/usr/bin/env python3
"""
合并多GPU并行生成的结果
"""
import json
import argparse
import os

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output_dir', type=str, default='/home/qianxu/PO4Vul/Data/BigVul_SFT')
    parser.add_argument('--final_output', type=str, default='/home/qianxu/PO4Vul/Data/BigVul_SFT/bigvul_train_sft.json')
    args = parser.parse_args()
    
    all_entries = []
    
    # 1. 加载之前已完成的checkpoint (前1400个样本)
    ckpt_file = os.path.join(args.output_dir, 'bigvul_train_sft_ckpt.json')
    if os.path.exists(ckpt_file):
        with open(ckpt_file, 'r') as f:
            ckpt_data = json.load(f)
        all_entries.extend(ckpt_data)
        print(f"Loaded checkpoint: {len(ckpt_data)} entries ({len(ckpt_data)//9} samples)")
    
    # 2. 加载各GPU的结果
    gpu_files = ['paired_gpu0.json', 'paired_gpu1.json', 'paired_gpu2.json', 'paired_gpu3.json']
    for gf in gpu_files:
        filepath = os.path.join(args.output_dir, gf)
        if os.path.exists(filepath):
            with open(filepath, 'r') as f:
                data = json.load(f)
            all_entries.extend(data)
            print(f"Loaded {gf}: {len(data)} entries ({len(data)//9} samples)")
    
    # 3. 加载非配对样本
    unpaired_files = ['unpaired_vul.json', 'unpaired_safe.json']
    for uf in unpaired_files:
        filepath = os.path.join(args.output_dir, uf)
        if os.path.exists(filepath):
            with open(filepath, 'r') as f:
                data = json.load(f)
            all_entries.extend(data)
            print(f"Loaded {uf}: {len(data)} entries ({len(data)//9} samples)")
    
    # 4. 保存合并结果
    with open(args.final_output, 'w') as f:
        json.dump(all_entries, f, ensure_ascii=False, indent=2)
    
    print(f"\nTotal: {len(all_entries)} entries ({len(all_entries)//9} samples)")
    print(f"Saved to: {args.final_output}")

if __name__ == "__main__":
    main()
