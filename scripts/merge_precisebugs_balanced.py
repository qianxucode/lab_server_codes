#!/usr/bin/env python3
"""合并PreciseBugs SFT数据 (1:1平衡版本)"""

import json
import os

OUTPUT_DIR = "/home/qianxu/PO4Vul/Data/PreciseBugs_SFT"

def main():
    print("=" * 60)
    print("合并PreciseBugs SFT数据 (1:1平衡)")
    print("=" * 60)
    
    all_entries = []
    
    # 合并漏洞样本
    for gpu in [4, 6]:
        path = os.path.join(OUTPUT_DIR, f"vul_gpu{gpu}.json")
        if os.path.exists(path):
            with open(path, 'r') as f:
                data = json.load(f)
            all_entries.extend(data)
            print(f"Loaded vul_gpu{gpu}.json: {len(data)} entries ({len(data)//9} 样本)")
    
    # 合并安全样本
    for gpu in [7, 8]:
        path = os.path.join(OUTPUT_DIR, f"safe_gpu{gpu}.json")
        if os.path.exists(path):
            with open(path, 'r') as f:
                data = json.load(f)
            all_entries.extend(data)
            print(f"Loaded safe_gpu{gpu}.json: {len(data)} entries ({len(data)//9} 样本)")
    
    # 保存合并结果
    output_path = os.path.join(OUTPUT_DIR, "precisebugs_train_sft.json")
    with open(output_path, 'w') as f:
        json.dump(all_entries, f, ensure_ascii=False, indent=2)
    
    print(f"\n合并完成: {output_path}")
    print(f"总entries: {len(all_entries)}")
    print(f"总样本数: {len(all_entries) // 9}")
    
    # 统计YES/NO比例
    yes_count = sum(1 for e in all_entries if e['output'].startswith('YES'))
    no_count = sum(1 for e in all_entries if e['output'].startswith('NO'))
    print(f"\nYES (漏洞): {yes_count}")
    print(f"NO (安全): {no_count}")
    
    # 检查reasoning质量
    print("\n" + "=" * 60)
    print("Reasoning质量检查")
    print("=" * 60)
    
    good = 0
    for i in range(0, len(all_entries), 9):
        output = all_entries[i]['output']
        if '`unknown`' not in output and 'arises from vulnerability' not in output:
            good += 1
    
    total = len(all_entries) // 9
    print(f"有效reasoning: {good}/{total} ({good/total*100:.1f}%)")

if __name__ == "__main__":
    main()
