"""
准备PreciseBugs验证集数据用于COPO评估
"""
import json
import argparse
import os
import pandas as pd

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_file", type=str, default="/home/qianxu/PO4Vul/Data/preciseBugs/val.csv")
    parser.add_argument("--output_file", type=str, default="/home/qianxu/PO4Vul/Data/PreciseBugs_COPO/precisebugs_valid_copo.jsonl")
    args = parser.parse_args()
    
    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
    
    df = pd.read_csv(args.input_file)
    
    results = []
    for _, row in df.iterrows():
        results.append({
            "func": row['processed_func'],
            "target": int(row['target']),
            "cwe": [],  # PreciseBugs没有CWE信息
            "data_name": row.get('data_name', '')
        })
    
    with open(args.output_file, 'w') as f:
        for item in results:
            f.write(json.dumps(item) + '\n')
    
    vul_count = sum(1 for r in results if r['target'] == 1)
    print(f"生成 {len(results)} 个验证样本到 {args.output_file}")
    print(f"  漏洞样本: {vul_count}, 非漏洞样本: {len(results) - vul_count}")

if __name__ == "__main__":
    main()
