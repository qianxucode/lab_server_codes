#!/usr/bin/env python3
"""
BigVul数据集划分脚本 - 同时输出配对和非配对样本
"""

import pandas as pd
import json
import os
from sklearn.model_selection import train_test_split
import argparse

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
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    print(f"Loading data...")
    df = pd.read_csv(args.input, low_memory=False)
    print(f"Total: {len(df)}")
    
    df['func_before_clean'] = df['func_before'].apply(clean_code)
    df['func_after_clean'] = df['func_after'].apply(clean_code)
    
    # 配对样本: before != after 且都存在
    paired_mask = (
        df['func_before_clean'].notna() & 
        df['func_after_clean'].notna() &
        (df['func_before_clean'] != df['func_after_clean'])
    )
    paired_df = df[paired_mask].copy()
    
    # 非配对样本: vul=1 但 before == after (只有漏洞代码)
    unpaired_mask = (
        df['func_before_clean'].notna() & 
        (df['vul'] == 1) &
        ((df['func_before_clean'] == df['func_after_clean']) | df['func_after_clean'].isna())
    )
    unpaired_df = df[unpaired_mask].copy()
    
    print(f"Paired samples: {len(paired_df)}")
    print(f"Unpaired samples (vul=1, no fix): {len(unpaired_df)}")
    
    # 划分配对样本
    train_paired, temp_paired = train_test_split(paired_df, test_size=0.2, random_state=args.seed)
    valid_paired, test_paired = train_test_split(temp_paired, test_size=0.5, random_state=args.seed)
    
    # 划分非配对样本
    if len(unpaired_df) > 0:
        train_unpaired, temp_unpaired = train_test_split(unpaired_df, test_size=0.2, random_state=args.seed)
        valid_unpaired, test_unpaired = train_test_split(temp_unpaired, test_size=0.5, random_state=args.seed)
    else:
        train_unpaired = valid_unpaired = test_unpaired = pd.DataFrame()
    
    def save_jsonl(df, path, is_paired=True):
        records = []
        for idx, row in df.iterrows():
            record = {
                'idx': int(row['Unnamed: 0']) if pd.notna(row.get('Unnamed: 0')) else idx,
                'cve_id': str(row.get('CVE ID', '')),
                'cwe_id': str(row.get('CWE ID', '')),
                'code_before': row['func_before_clean'],
                'vul': int(row['vul']),
                'summary': str(row.get('Summary', ''))[:500] if pd.notna(row.get('Summary')) else ''
            }
            if is_paired:
                record['code_after'] = row['func_after_clean']
            records.append(record)
        
        with open(path, 'w') as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')
        print(f"Saved {len(records)} to {path}")
    
    # 保存配对样本
    save_jsonl(train_paired, os.path.join(args.output_dir, 'bigvul_train_paired.jsonl'), True)
    save_jsonl(valid_paired, os.path.join(args.output_dir, 'bigvul_valid_paired.jsonl'), True)
    save_jsonl(test_paired, os.path.join(args.output_dir, 'bigvul_test_paired.jsonl'), True)
    
    # 保存非配对样本
    if len(train_unpaired) > 0:
        save_jsonl(train_unpaired, os.path.join(args.output_dir, 'bigvul_train_unpaired.jsonl'), False)
        save_jsonl(valid_unpaired, os.path.join(args.output_dir, 'bigvul_valid_unpaired.jsonl'), False)
        save_jsonl(test_unpaired, os.path.join(args.output_dir, 'bigvul_test_unpaired.jsonl'), False)
    
    print("\nSummary:")
    print(f"  Paired - Train: {len(train_paired)}, Valid: {len(valid_paired)}, Test: {len(test_paired)}")
    print(f"  Unpaired - Train: {len(train_unpaired)}, Valid: {len(valid_unpaired)}, Test: {len(test_unpaired)}")

if __name__ == '__main__':
    main()
