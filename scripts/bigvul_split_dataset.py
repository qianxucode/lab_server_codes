#!/usr/bin/env python3
"""
BigVul数据集划分脚本
按8:1:1比例划分为train/valid/test
只保留有配对代码（func_before和func_after都存在）的样本
"""

import pandas as pd
import json
import os
from sklearn.model_selection import train_test_split
import argparse

def clean_code(code):
    """清理代码字符串"""
    if pd.isna(code) or not isinstance(code, str):
        return None
    code = code.strip()
    if not code or code == 'nan':
        return None
    return code

def main():
    parser = argparse.ArgumentParser(description='Split BigVul dataset')
    parser.add_argument('--input', type=str, 
                        default='/home/qianxu/PO4Vul/Data/BigVul/MSR_data_cleaned.csv',
                        help='Input BigVul CSV file')
    parser.add_argument('--output_dir', type=str,
                        default='/home/qianxu/PO4Vul/Data/BigVul_Split',
                        help='Output directory for split data')
    parser.add_argument('--train_ratio', type=float, default=0.8,
                        help='Training data ratio')
    parser.add_argument('--valid_ratio', type=float, default=0.1,
                        help='Validation data ratio')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    print(f"Loading BigVul data from {args.input}...")
    df = pd.read_csv(args.input, low_memory=False)
    print(f"Total samples: {len(df)}")
    
    # 筛选有配对代码的漏洞样本（有func_before和func_after）
    df['func_before_clean'] = df['func_before'].apply(clean_code)
    df['func_after_clean'] = df['func_after'].apply(clean_code)
    
    # 只保留同时有before和after代码的样本（paired data）
    paired_df = df[
        (df['func_before_clean'].notna()) & 
        (df['func_after_clean'].notna()) &
        (df['func_before_clean'] != df['func_after_clean'])  # 确保代码不同
    ].copy()
    
    print(f"Paired samples (both before & after exist): {len(paired_df)}")
    print(f"Vulnerability distribution in paired data:")
    print(paired_df['vul'].value_counts())
    
    # 划分数据集
    # 先分出test集
    train_valid_df, test_df = train_test_split(
        paired_df, 
        test_size=(1 - args.train_ratio - args.valid_ratio),
        random_state=args.seed,
        stratify=paired_df['vul'] if len(paired_df['vul'].unique()) > 1 else None
    )
    
    # 再从train_valid中分出valid集
    valid_ratio_adjusted = args.valid_ratio / (args.train_ratio + args.valid_ratio)
    train_df, valid_df = train_test_split(
        train_valid_df,
        test_size=valid_ratio_adjusted,
        random_state=args.seed,
        stratify=train_valid_df['vul'] if len(train_valid_df['vul'].unique()) > 1 else None
    )
    
    print(f"\nDataset split:")
    print(f"  Train: {len(train_df)} samples")
    print(f"  Valid: {len(valid_df)} samples")
    print(f"  Test: {len(test_df)} samples")
    
    # 转换为JSONL格式保存
    def df_to_jsonl(df, output_path, prefix=""):
        records = []
        for idx, row in df.iterrows():
            record = {
                'idx': int(row['Unnamed: 0']) if pd.notna(row.get('Unnamed: 0')) else idx,
                'cve_id': str(row.get('CVE ID', '')),
                'cwe_id': str(row.get('CWE ID', '')),
                'code_before': row['func_before_clean'],  # 漏洞代码
                'code_after': row['func_after_clean'],    # 修复后代码
                'vul': int(row['vul']),
                'project': str(row.get('project', '')),
                'commit_id': str(row.get('commit_id', '')),
                'summary': str(row.get('Summary', ''))[:500] if pd.notna(row.get('Summary')) else ''
            }
            records.append(record)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            for record in records:
                f.write(json.dumps(record, ensure_ascii=False) + '\n')
        
        print(f"{prefix}Saved {len(records)} records to {output_path}")
    
    df_to_jsonl(train_df, os.path.join(args.output_dir, 'bigvul_train.jsonl'), "  ")
    df_to_jsonl(valid_df, os.path.join(args.output_dir, 'bigvul_valid.jsonl'), "  ")
    df_to_jsonl(test_df, os.path.join(args.output_dir, 'bigvul_test.jsonl'), "  ")
    
    # 保存统计信息
    stats = {
        'total_samples': len(df),
        'paired_samples': len(paired_df),
        'train_samples': len(train_df),
        'valid_samples': len(valid_df),
        'test_samples': len(test_df),
        'train_ratio': args.train_ratio,
        'valid_ratio': args.valid_ratio,
        'test_ratio': 1 - args.train_ratio - args.valid_ratio,
        'seed': args.seed
    }
    
    with open(os.path.join(args.output_dir, 'split_stats.json'), 'w') as f:
        json.dump(stats, f, indent=2)
    
    print(f"\nStats saved to {os.path.join(args.output_dir, 'split_stats.json')}")
    print("Done!")

if __name__ == '__main__':
    main()
