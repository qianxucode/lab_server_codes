"""
准备PrimeVul验证集数据用于COPO评估
使用paired验证集数据，保持类别平衡
"""
import json
import argparse
import os
import random

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_file", type=str, default="/home/qianxu/PO4Vul/Data/PrimeVul/primevul_valid_paired.jsonl")
    parser.add_argument("--output_file", type=str, default="/home/qianxu/PO4Vul/Data/PrimeVul_COPO/primevul_valid_copo.jsonl")
    parser.add_argument("--max_samples", type=int, default=3000, help="最大样本数（会保持平衡）")
    args = parser.parse_args()
    
    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
    
    # 读取paired数据
    all_samples = []
    with open(args.input_file, 'r') as f:
        for line in f:
            item = json.loads(line)
            all_samples.append({
                "func": item['func'],
                "target": item['target'],
                "cwe": item.get('cwe', []),
                "commit_id": item.get('commit_id', '')
            })
    
    print(f"原始样本数: {len(all_samples)}")
    
    # 如果样本数超过限制，进行采样（保持平衡）
    if len(all_samples) > args.max_samples:
        # 分离漏洞和非漏洞样本
        vul_samples = [s for s in all_samples if s['target'] == 1]
        non_vul_samples = [s for s in all_samples if s['target'] == 0]
        
        # 每类采样一半
        n_each = args.max_samples // 2
        random.seed(42)
        vul_samples = random.sample(vul_samples, min(n_each, len(vul_samples)))
        non_vul_samples = random.sample(non_vul_samples, min(n_each, len(non_vul_samples)))
        
        results = vul_samples + non_vul_samples
        random.shuffle(results)
    else:
        results = all_samples
    
    with open(args.output_file, 'w') as f:
        for item in results:
            f.write(json.dumps(item) + '\n')
    
    vul_count = sum(1 for r in results if r['target'] == 1)
    print(f"生成 {len(results)} 个验证样本到 {args.output_file}")
    print(f"  漏洞样本: {vul_count}, 非漏洞样本: {len(results) - vul_count}")

if __name__ == "__main__":
    main()
