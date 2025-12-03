#!/usr/bin/env python3
"""合并PreciseBugs SFT数据"""

import json
import os

OUTPUT_DIR = "/home/qianxu/PO4Vul/Data/PreciseBugs_SFT"

def merge_files(pattern, output_name):
    """合并指定模式的文件"""
    all_entries = []
    
    for gpu in [4, 5, 6, 7]:  # 使用GPU 4-7
        path = os.path.join(OUTPUT_DIR, f"{pattern}_gpu{gpu}.json")
        if os.path.exists(path):
            with open(path, 'r') as f:
                data = json.load(f)
            all_entries.extend(data)
            print(f"Loaded {len(data)} entries from {path}")
    
    if all_entries:
        output_path = os.path.join(OUTPUT_DIR, output_name)
        with open(output_path, 'w') as f:
            json.dump(all_entries, f, ensure_ascii=False, indent=2)
        print(f"Merged {len(all_entries)} entries to {output_path}")
        print(f"样本数: {len(all_entries) // 9}")
    
    return all_entries

def main():
    print("=" * 60)
    print("合并PreciseBugs SFT数据")
    print("=" * 60)
    
    # 合并训练集
    print("\n【训练集】")
    train_data = merge_files("train", "precisebugs_train_sft.json")
    
    # 检查验证集和测试集（如果有）
    for split in ['val', 'test']:
        path = os.path.join(OUTPUT_DIR, f"{split}.json")
        if os.path.exists(path):
            with open(path, 'r') as f:
                data = json.load(f)
            print(f"\n【{split}集】: {len(data)} entries, {len(data)//9} 样本")
    
    print("\n" + "=" * 60)
    print("合并完成!")
    print("=" * 60)

if __name__ == "__main__":
    main()
