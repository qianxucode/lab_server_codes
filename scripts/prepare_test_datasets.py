"""
准备三个数据集的测试集，转换为统一的评估格式
输出格式: {"func": "代码", "target": 0或1, "cwe": ["CWE-xxx"]}
"""
import json
import pandas as pd
import os

OUTPUT_DIR = "/home/qianxu/PO4Vul/Data/TestSets"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def prepare_bigvul_test():
    """BigVul: 配对数据拆分为两条记录"""
    input_file = "/home/qianxu/PO4Vul/Data/BigVul_Split/test_paired.jsonl"
    output_file = os.path.join(OUTPUT_DIR, "bigvul_test.jsonl")
    
    samples = []
    with open(input_file) as f:
        for line in f:
            d = json.loads(line)
            cwe = [d.get('cwe_id')] if d.get('cwe_id') else []
            
            # code_before = 漏洞代码 (target=1)
            samples.append({
                "func": d['code_before'],
                "target": 1,
                "cwe": cwe,
                "idx": f"{d['idx']}_before",
                "cve_id": d.get('cve_id')
            })
            
            # code_after = 修复代码 (target=0)
            samples.append({
                "func": d['code_after'],
                "target": 0,
                "cwe": cwe,
                "idx": f"{d['idx']}_after",
                "cve_id": d.get('cve_id')
            })
    
    with open(output_file, 'w') as f:
        for s in samples:
            f.write(json.dumps(s) + '\n')
    
    print(f"BigVul Test: {len(samples)} 样本 -> {output_file}")
    return len(samples)

def prepare_precisebugs_test():
    """PreciseBugs: CSV转JSONL"""
    input_file = "/home/qianxu/PO4Vul/Data/preciseBugs/test.csv"
    output_file = os.path.join(OUTPUT_DIR, "precisebugs_test.jsonl")
    
    df = pd.read_csv(input_file)
    
    samples = []
    for _, row in df.iterrows():
        samples.append({
            "func": row['processed_func'],
            "target": int(row['target']),
            "cwe": [],  # PreciseBugs没有CWE信息
            "data_name": row.get('data_name', '')
        })
    
    with open(output_file, 'w') as f:
        for s in samples:
            f.write(json.dumps(s) + '\n')
    
    print(f"PreciseBugs Test: {len(samples)} 样本 -> {output_file}")
    return len(samples)

def prepare_primevul_test():
    """PrimeVul: 已经是正确格式，只需复制"""
    input_file = "/home/qianxu/PO4Vul/Data/PrimeVul/primevul_test_paired.jsonl"
    output_file = os.path.join(OUTPUT_DIR, "primevul_test.jsonl")
    
    samples = []
    with open(input_file) as f:
        for line in f:
            d = json.loads(line)
            samples.append({
                "func": d['func'],
                "target": d['target'],
                "cwe": d.get('cwe', []),
                "project": d.get('project'),
                "commit_id": d.get('commit_id')
            })
    
    with open(output_file, 'w') as f:
        for s in samples:
            f.write(json.dumps(s) + '\n')
    
    print(f"PrimeVul Test: {len(samples)} 样本 -> {output_file}")
    return len(samples)

if __name__ == "__main__":
    print("=" * 60)
    print("准备测试数据集")
    print("=" * 60)
    
    n1 = prepare_bigvul_test()
    n2 = prepare_precisebugs_test()
    n3 = prepare_primevul_test()
    
    print("\n" + "=" * 60)
    print("总结")
    print("=" * 60)
    print(f"BigVul Test:      {n1} 样本 (1088对拆分)")
    print(f"PreciseBugs Test: {n2} 样本")
    print(f"PrimeVul Test:    {n3} 样本")
    print(f"\n输出目录: {OUTPUT_DIR}")
