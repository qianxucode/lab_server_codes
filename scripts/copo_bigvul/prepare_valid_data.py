"""
准备BigVul验证集用于COPO评估
将paired数据转换为单独的样本，保留CWE信息
"""
import json
import os

INPUT_FILE = "/home/qianxu/PO4Vul/Data/BigVul_Split/valid_paired.jsonl"
OUTPUT_FILE = "/home/qianxu/PO4Vul/Data/BigVul_COPO/bigvul_valid_copo.jsonl"

os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)

samples = []
with open(INPUT_FILE, 'r') as f:
    for line in f:
        d = json.loads(line)
        cwe_id = d.get('cwe_id', None)
        cwe_list = [cwe_id] if cwe_id else []
        
        # code_before = 漏洞代码 (target=1)
        samples.append({
            "func": d['code_before'],
            "target": 1,
            "cwe": cwe_list,
            "idx": f"{d['idx']}_before",
            "commit_id": d.get('cve_id', str(d['idx']))
        })
        
        # code_after = 修复代码 (target=0)
        samples.append({
            "func": d['code_after'],
            "target": 0,
            "cwe": cwe_list,
            "idx": f"{d['idx']}_after",
            "commit_id": d.get('cve_id', str(d['idx']))
        })

with open(OUTPUT_FILE, 'w') as f:
    for s in samples:
        f.write(json.dumps(s) + '\n')

print(f"已生成 {len(samples)} 个验证样本 -> {OUTPUT_FILE}")
