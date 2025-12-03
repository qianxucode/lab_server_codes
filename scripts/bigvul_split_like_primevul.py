#!/usr/bin/env python3
"""
BigVul数据集划分 - 与PrimeVul保持一致
包含：配对样本(70%) + 非配对漏洞(10%) + 非配对安全(20%)
"""

import pandas as pd
import json
import os
from sklearn.model_selection import train_test_split
import argparse
import random

def clean_code(code):
    if pd.isna(code) or not isinstance(code, str):
        return None
    code = code.strip()
    if not code or code == 'nan':
        return None
    return code

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=str, default='/home/qianxu/PO4Vul/Data/BigVul/MSR_data_cleaned.csv')
    parser.add_argument('--output_dir', type=str, default='/home/qianxu/PO4Vul/Data/BigVul_Split')
    parser.add_argument('--seed', type=int, default=42)
    # PrimeVul比例: 配对70%, 非配对漏洞10%, 非配对安全20%
    parser.add_argument('--unpaired_vul_ratio', type=float, default=0.15)  # 相对于配对数量
    parser.add_argument('--unpaired_safe_ratio', type=float, default=0.28)  # 相对于配对数量
    args = parser.parse_args()
    
    random.seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    
    print(f"Loading data...")
    df = pd.read_csv(args.input, low_memory=False)
    print(f"Total: {len(df):,}")
    
    df['func_before_clean'] = df['func_before'].apply(clean_code)
    df['func_after_clean'] = df['func_after'].apply(clean_code)
    
    # 1. 配对样本: vul=1 且 before != after
    paired_mask = (
        df['func_before_clean'].notna() & 
        df['func_after_clean'].notna() &
        (df['vul'] == 1) &
        (df['func_before_clean'] != df['func_after_clean'])
    )
    paired_df = df[paired_mask].copy()
    print(f"Paired (vul=1, before≠after): {len(paired_df):,}")
    
    # 2. 非配对漏洞: vul=1 且 before == after (或者从配对中抽取一部分只用before)
    # BigVul中这种情况很少(只有20个)，所以从vul=1中随机抽取
    vul_only_count = int(len(paired_df) * args.unpaired_vul_ratio)
    
    # 3. 非配对安全: vul=0
    safe_df = df[(df['vul'] == 0) & df['func_before_clean'].notna()].copy()
    safe_count = int(len(paired_df) * args.unpaired_safe_ratio)
    safe_sample = safe_df.sample(n=min(safe_count, len(safe_df)), random_state=args.seed)
    print(f"Safe samples (vul=0): {len(safe_sample):,} (from {len(safe_df):,})")
    
    # 划分配对样本 8:1:1
    train_paired, temp_paired = train_test_split(paired_df, test_size=0.2, random_state=args.seed)
    valid_paired, test_paired = train_test_split(temp_paired, test_size=0.5, random_state=args.seed)
    
    # 从训练配对样本中抽取一部分作为"非配对漏洞"(只用before代码)
    unpaired_vul_count = int(len(train_paired) * args.unpaired_vul_ratio)
    unpaired_vul_indices = random.sample(range(len(train_paired)), min(unpaired_vul_count, len(train_paired)))
    unpaired_vul = train_paired.iloc[unpaired_vul_indices].copy()
    print(f"Unpaired vul samples: {len(unpaired_vul):,}")
    
    # 划分安全样本
    train_safe, temp_safe = train_test_split(safe_sample, test_size=0.2, random_state=args.seed)
    valid_safe, test_safe = train_test_split(temp_safe, test_size=0.5, random_state=args.seed)
    
    def save_paired(df, path):
        records = []
        for idx, row in df.iterrows():
            record = {
                'idx': int(row['Unnamed: 0']) if pd.notna(row.get('Unnamed: 0')) else idx,
                'cve_id': str(row.get('CVE ID', '')),
                'cwe_id': str(row.get('CWE ID', '')),
                'code_before': row['func_before_clean'],
                'code_after': row['func_after_clean'],
                'vul': 1,
                'type': 'paired',
                'summary': str(row.get('Summary', ''))[:500] if pd.notna(row.get('Summary')) else ''
            }
            records.append(record)
        with open(path, 'w') as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')
        return len(records)
    
    def save_unpaired_vul(df, path):
        records = []
        for idx, row in df.iterrows():
            record = {
                'idx': int(row['Unnamed: 0']) if pd.notna(row.get('Unnamed: 0')) else idx,
                'cve_id': str(row.get('CVE ID', '')),
                'cwe_id': str(row.get('CWE ID', '')),
                'code': row['func_before_clean'],  # 只有漏洞代码
                'vul': 1,
                'type': 'unpaired_vul',
                'summary': str(row.get('Summary', ''))[:500] if pd.notna(row.get('Summary')) else ''
            }
            records.append(record)
        with open(path, 'w') as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')
        return len(records)
    
    def save_unpaired_safe(df, path):
        records = []
        for idx, row in df.iterrows():
            record = {
                'idx': int(row['Unnamed: 0']) if pd.notna(row.get('Unnamed: 0')) else idx,
                'code': row['func_before_clean'],  # 安全代码
                'vul': 0,
                'type': 'unpaired_safe'
            }
            records.append(record)
        with open(path, 'w') as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')
        return len(records)
    
    # 保存文件
    n1 = save_paired(train_paired, os.path.join(args.output_dir, 'train_paired.jsonl'))
    n2 = save_paired(valid_paired, os.path.join(args.output_dir, 'valid_paired.jsonl'))
    n3 = save_paired(test_paired, os.path.join(args.output_dir, 'test_paired.jsonl'))
    
    n4 = save_unpaired_vul(unpaired_vul, os.path.join(args.output_dir, 'train_unpaired_vul.jsonl'))
    
    n5 = save_unpaired_safe(train_safe, os.path.join(args.output_dir, 'train_unpaired_safe.jsonl'))
    n6 = save_unpaired_safe(valid_safe, os.path.join(args.output_dir, 'valid_unpaired_safe.jsonl'))
    n7 = save_unpaired_safe(test_safe, os.path.join(args.output_dir, 'test_unpaired_safe.jsonl'))
    
    total_train = n1 + n4 + n5
    print()
    print("="*50)
    print("Summary (Train set):")
    print(f"  Paired:        {n1:,} ({n1/total_train*100:.1f}%)")
    print(f"  Unpaired Vul:  {n4:,} ({n4/total_train*100:.1f}%)")
    print(f"  Unpaired Safe: {n5:,} ({n5/total_train*100:.1f}%)")
    print(f"  Total:         {total_train:,}")
    print("="*50)
    
    # 保存统计
    stats = {
        'train_paired': n1,
        'train_unpaired_vul': n4,
        'train_unpaired_safe': n5,
        'train_total': total_train,
        'valid_paired': n2,
        'test_paired': n3
    }
    with open(os.path.join(args.output_dir, 'split_stats_v2.json'), 'w') as f:
        json.dump(stats, f, indent=2)

if __name__ == '__main__':
    main()
