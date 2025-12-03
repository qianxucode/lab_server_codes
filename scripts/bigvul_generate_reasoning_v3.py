#!/usr/bin/env python3
"""
BigVul SFT数据生成 V3 - 与PrimeVul完全一致
支持三种类型：配对(70%) + 非配对漏洞(10%) + 非配对安全(20%)
"""

import json
import os
import argparse
import difflib
from tqdm import tqdm
from typing import List, Dict
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


# ============== Instruction模板 ==============
INST_FULL = """You are a security expert that is good at static program analysis. Please analyze the following code and indicate your analysis result with one of the options: 
(1) YES: A security vulnerability detected.
(2) NO: No security vulnerability.
"""

INST_DIFF = """You are a security expert that is good at static program analysis. Please analyze the following vulnerability and corresponding repaired code:
"""

INST_LOCATE = """You are a security expert that is good at static program analysis. Please identify any security vulnerability detected in the following code, and specify the lines where they triggered or the fixed code.
    (1) YES: A security vulnerability detected.
    (2) NO: No security vulnerability.
"""

INST_FLOW = """You are a security expert that is good at static program analysis. Please identify any security vulnerability detected in the following code, and extract the control flow and data flow step by step for target code.
    (1) YES: A security vulnerability detected.
    (2) NO: No security vulnerability.
"""

INST_WHY = """You are a security expert that is good at static program analysis. Please identify any security vulnerability detected in the following code, and explain why the vulnerability triggered / does not triggered.
    (1) YES: A security vulnerability detected.
    (2) NO: No security vulnerability.
"""


def load_jsonl(path):
    data = []
    if os.path.exists(path):
        with open(path, 'r') as f:
            for line in f:
                if line.strip():
                    data.append(json.loads(line))
    return data


def generate_response(model, tokenizer, prompt, max_tokens=400):
    messages = [{"role": "system", "content": "You are a security expert."}, {"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([text], return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_tokens, temperature=0.3, top_p=0.9, do_sample=True,
                            pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(out[0][len(inputs.input_ids[0]):], skip_special_tokens=True).strip()


def analyze_with_llm(model, tokenizer, code, cwe_id, summary, has_diff=False, diff_text=""):
    if has_diff:
        prompt = f"""Analyze this vulnerability fix.
Diff: {diff_text[:1500]}
CWE: {cwe_id}, Summary: {summary[:150]}
Return JSON: {{"vul_line": <num>, "key_elem": "<var/func>", "vul_reason": "<why>", "fix_reason": "<how>"}}"""
    else:
        prompt = f"""Analyze this code for vulnerability.
Code: {code[:2000]}
CWE: {cwe_id}, Summary: {summary[:150]}
Return JSON: {{"vul_line": <num>, "key_elem": "<var/func>", "reason": "<why>"}}"""
    
    resp = generate_response(model, tokenizer, prompt, 300)
    try:
        if '{' in resp:
            return json.loads(resp[resp.find('{'):resp.rfind('}')+1])
    except:
        pass
    return {"vul_line": 1, "key_elem": "unknown", "reason": "security issue", "vul_reason": "vulnerability", "fix_reason": "fix applied"}


def gen_entries_paired(item, analysis):
    """配对样本：生成9条，Entry0=YES, Entry1=NO"""
    entries = []
    vl = analysis.get('vul_line', 1)
    ke = analysis.get('key_elem', 'unknown')
    vr = analysis.get('vul_reason', analysis.get('reason', 'vulnerability'))
    fr = analysis.get('fix_reason', 'fix applied')
    cb, ca = item['code_before'], item['code_after']
    
    # Entry 0: 漏洞完整
    entries.append({"instruction": INST_FULL, "input": cb,
        "output": f"YES: A security vulnerability detected.\nReason:\n1. The vulnerability in target code arises in line {vl}.\n2. Specifically, line {vl} contains `{ke}` Variable/Function. Then the control flow contains the execution path leading to vulnerability. The data flow contains data reaching this point.\n3. First, the vulnerability in line {vl} arises from {vr}. Then, in combination with the control flow and data flow, this can lead to security issues. Finally, this code needs to be fixed."})
    
    # Entry 1: 修复完整
    entries.append({"instruction": INST_FULL, "input": ca,
        "output": f"NO: No security vulnerability.\nReason:\n[Interpretation]:\n1. The fixed code in target code arises in line {vl}.\n2. Specifically, the fix contains proper security checks. Then the control flow ensures validation. The data flow is handled securely.\n3. First, the fix arises from {fr}. Then, in combination with the control flow and data flow, this properly addresses the vulnerability. Finally, the code is now secure."})
    
    # Entry 2: Diff
    diff_in = f"--- fix_before.c\n+++ fix_after.c\n{cb[:800]}\n---\n{ca[:800]}"
    entries.append({"instruction": INST_DIFF, "input": diff_in,
        "output": f"A security vulnerability detected reason:\n1. The vulnerability in target code arises in line {vl}.\n2. Specifically, line {vl} contains `{ke}`. The control flow and data flow lead to vulnerability.\n3. First, the vulnerability arises from {vr}.\nNo security vulnerability reason:\n[Interpretation]:\n1. The fixed code addresses the issue.\n2. The fix ensures proper validation.\n3. First, the fix arises from {fr}. The vulnerability is resolved."})
    
    # Entry 3-5: 漏洞简化
    entries.append({"instruction": INST_LOCATE, "input": cb, "output": f"YES: A security vulnerability detected.\nReason:\nThe vulnerability in target code arises in line {vl}."})
    entries.append({"instruction": INST_FLOW, "input": cb, "output": f"YES: A security vulnerability detected.\nReason:\nSpecifically, line {vl} contains `{ke}` Variable/Function. Then the control flow contains the path leading to vulnerability. The data flow contains the data reaching this point."})
    entries.append({"instruction": INST_WHY, "input": cb, "output": f"YES: A security vulnerability detected.\nReason:\nFirst, the vulnerability in line {vl} arises from {vr}. Then, in combination with the control flow and data flow, this can be exploited. Finally, this code needs fixing."})
    
    # Entry 6-8: 修复简化
    entries.append({"instruction": INST_LOCATE, "input": ca, "output": f"NO: No security vulnerability.\nReason:\nThe fixed code in target code arises in line {vl}."})
    entries.append({"instruction": INST_FLOW, "input": ca, "output": f"NO: No security vulnerability.\nReason:\nSpecifically, the fix contains proper security measures. The control flow ensures validation. The data flow is handled securely."})
    entries.append({"instruction": INST_WHY, "input": ca, "output": f"NO: No security vulnerability.\nReason:\nFirst, the fix arises from {fr}. Then, the vulnerability is properly addressed. Finally, the code is now secure."})
    
    return entries


def gen_entries_unpaired_vul(item, analysis):
    """非配对漏洞：生成9条，Entry0=YES, Entry1=YES (同代码不同角度)"""
    entries = []
    vl = analysis.get('vul_line', 1)
    ke = analysis.get('key_elem', 'unknown')
    vr = analysis.get('reason', 'vulnerability detected')
    code = item['code']
    
    # Entry 0: 完整分析
    entries.append({"instruction": INST_FULL, "input": code,
        "output": f"YES: A security vulnerability detected.\nReason:\n1. The vulnerability in target code arises in line {vl}.\n2. Specifically, line {vl} contains `{ke}` Variable/Function. Then the control flow contains the execution path leading to vulnerability. The data flow contains data reaching this point.\n3. First, the vulnerability in line {vl} arises from {vr}. Then, in combination with the control flow and data flow, this can lead to security issues. Finally, this code needs to be fixed."})
    
    # Entry 1: 不同角度分析
    entries.append({"instruction": INST_FULL, "input": code,
        "output": f"YES: A security vulnerability detected.\nReason:\n1. The vulnerability in target code arises in line {vl}.\n2. Specifically, line {vl} contains `{ke}`. The control flow shows how execution reaches this vulnerable point. The data flow traces how untrusted data may reach this location.\n3. First, {vr}. Then, the lack of proper validation allows exploitation. Finally, proper security measures are needed."})
    
    # Entry 2: Diff风格(只有漏洞)
    entries.append({"instruction": INST_DIFF, "input": f"--- vulnerable_code.c\n{code[:1200]}",
        "output": f"A security vulnerability detected reason:\n1. The vulnerability in target code arises in line {vl}.\n2. Specifically, line {vl} contains `{ke}`. The code lacks proper validation.\n3. First, {vr}. The code needs security fixes."})
    
    # Entry 3-5: 简化
    entries.append({"instruction": INST_LOCATE, "input": code, "output": f"YES: A security vulnerability detected.\nReason:\nThe vulnerability in target code arises in line {vl}."})
    entries.append({"instruction": INST_FLOW, "input": code, "output": f"YES: A security vulnerability detected.\nReason:\nSpecifically, line {vl} contains `{ke}` Variable/Function. Then the control flow contains the path leading to vulnerability. The data flow contains the data reaching this point."})
    entries.append({"instruction": INST_WHY, "input": code, "output": f"YES: A security vulnerability detected.\nReason:\nFirst, the vulnerability in line {vl} arises from {vr}. Then, in combination with the control flow and data flow, this can be exploited. Finally, this code needs fixing."})
    
    # Entry 6-8: 更多角度
    entries.append({"instruction": INST_LOCATE, "input": code, "output": f"YES: A security vulnerability detected.\nReason:\nThe vulnerable code is located in line {vl}, involving `{ke}`."})
    entries.append({"instruction": INST_FLOW, "input": code, "output": f"YES: A security vulnerability detected.\nReason:\nThe control flow leads to line {vl} where `{ke}` is used insecurely. The data flow shows potential for exploitation."})
    entries.append({"instruction": INST_WHY, "input": code, "output": f"YES: A security vulnerability detected.\nReason:\n{vr}. This makes the code vulnerable and requires proper security measures."})
    
    return entries


def gen_entries_unpaired_safe(item):
    """非配对安全：生成9条，Entry0=NO, Entry1=NO"""
    entries = []
    code = item['code']
    
    # Entry 0: 完整分析
    entries.append({"instruction": INST_FULL, "input": code,
        "output": "NO: No security vulnerability.\nReason:\n[Interpretation]:\n1. The code follows secure coding practices.\n2. Specifically, the code contains proper validation and security checks. The control flow ensures safe execution. The data flow is handled securely.\n3. First, the code properly validates inputs and handles edge cases. Then, in combination with the control flow and data flow, no exploitable vulnerabilities are present. Finally, the code is secure."})
    
    # Entry 1: 不同角度
    entries.append({"instruction": INST_FULL, "input": code,
        "output": "NO: No security vulnerability.\nReason:\n[Interpretation]:\n1. No security vulnerability is detected in the code.\n2. The code implements proper security measures. The control flow does not lead to exploitable paths. The data flow is properly sanitized.\n3. First, the implementation follows secure coding guidelines. Then, proper validation prevents exploitation. Finally, this code is safe."})
    
    # Entry 2: Diff风格
    entries.append({"instruction": INST_DIFF, "input": f"--- code.c\n{code[:1200]}",
        "output": "No security vulnerability reason:\n[Interpretation]:\n1. The code is secure.\n2. Proper validation and security checks are in place.\n3. The code follows secure coding practices and is not vulnerable."})
    
    # Entry 3-5: 简化
    entries.append({"instruction": INST_LOCATE, "input": code, "output": "NO: No security vulnerability.\nReason:\nNo vulnerable code detected. The code follows secure practices."})
    entries.append({"instruction": INST_FLOW, "input": code, "output": "NO: No security vulnerability.\nReason:\nThe control flow does not lead to exploitable paths. The data flow is properly handled and validated."})
    entries.append({"instruction": INST_WHY, "input": code, "output": "NO: No security vulnerability.\nReason:\nThe code implements proper security measures and validation. No exploitable vulnerabilities are present."})
    
    # Entry 6-8: 更多角度
    entries.append({"instruction": INST_LOCATE, "input": code, "output": "NO: No security vulnerability.\nReason:\nThe code is secure with no vulnerable lines detected."})
    entries.append({"instruction": INST_FLOW, "input": code, "output": "NO: No security vulnerability.\nReason:\nThe control flow is secure. The data flow contains proper validation at all points."})
    entries.append({"instruction": INST_WHY, "input": code, "output": "NO: No security vulnerability.\nReason:\nThe code follows secure coding practices, properly validates inputs, and handles data securely."})
    
    return entries


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_dir', type=str, default='/home/qianxu/PO4Vul/Data/BigVul_Split')
    parser.add_argument('--output', type=str, required=True)
    parser.add_argument('--model_path', type=str, default='/home/qianxu/PO4Vul/Model/Qwen2.5-Coder-32B-Instruct/Qwen/Qwen2___5-Coder-32B-Instruct')
    parser.add_argument('--max_paired', type=int, default=None)
    parser.add_argument('--max_unpaired_vul', type=int, default=None)
    parser.add_argument('--max_unpaired_safe', type=int, default=None)
    parser.add_argument('--resume_from', type=int, default=0)
    parser.add_argument('--save_every', type=int, default=20)
    parser.add_argument('--load_in_4bit', action='store_true')
    args = parser.parse_args()
    
    # 加载模型
    print("Loading model...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    load_kw = {"device_map": "auto", "trust_remote_code": True}
    if args.load_in_4bit:
        load_kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True, bnb_4bit_quant_type="nf4")
    else:
        load_kw["torch_dtype"] = torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(args.model_path, **load_kw)
    model.eval()
    print("Model loaded.")
    
    # 加载数据
    paired = load_jsonl(os.path.join(args.input_dir, 'train_paired.jsonl'))
    unpaired_vul = load_jsonl(os.path.join(args.input_dir, 'train_unpaired_vul.jsonl'))
    unpaired_safe = load_jsonl(os.path.join(args.input_dir, 'train_unpaired_safe.jsonl'))
    
    if args.max_paired: paired = paired[:args.max_paired]
    if args.max_unpaired_vul: unpaired_vul = unpaired_vul[:args.max_unpaired_vul]
    if args.max_unpaired_safe: unpaired_safe = unpaired_safe[:args.max_unpaired_safe]
    
    print(f"Paired: {len(paired)}, Unpaired Vul: {len(unpaired_vul)}, Unpaired Safe: {len(unpaired_safe)}")
    
    all_entries = []
    ckpt = args.output.replace('.json', '_ckpt.json')
    if args.resume_from > 0 and os.path.exists(ckpt):
        with open(ckpt, 'r') as f: all_entries = json.load(f)
        print(f"Resumed with {len(all_entries)} entries")
    
    # 处理配对
    print("\n=== Processing Paired ===")
    for i in tqdm(range(args.resume_from, len(paired)), desc="Paired"):
        item = paired[i]
        try:
            diff = '\n'.join(difflib.unified_diff(item['code_before'].splitlines(), item['code_after'].splitlines(), lineterm=''))
            ana = analyze_with_llm(model, tokenizer, item['code_before'], item.get('cwe_id',''), item.get('summary',''), True, diff)
            all_entries.extend(gen_entries_paired(item, ana))
        except Exception as e:
            print(f"\nError at {i}: {e}")
        if (i+1) % args.save_every == 0:
            with open(ckpt, 'w') as f: json.dump(all_entries, f, ensure_ascii=False)
            print(f"\nCkpt: {len(all_entries)}")
    
    # 处理非配对漏洞
    print("\n=== Processing Unpaired Vul ===")
    for i in tqdm(range(len(unpaired_vul)), desc="Unpaired Vul"):
        item = unpaired_vul[i]
        try:
            ana = analyze_with_llm(model, tokenizer, item['code'], item.get('cwe_id',''), item.get('summary',''), False)
            all_entries.extend(gen_entries_unpaired_vul(item, ana))
        except Exception as e:
            print(f"\nError: {e}")
        if (i+1) % args.save_every == 0:
            with open(ckpt, 'w') as f: json.dump(all_entries, f, ensure_ascii=False)
    
    # 处理非配对安全（不需要LLM分析）
    print("\n=== Processing Unpaired Safe ===")
    for i in tqdm(range(len(unpaired_safe)), desc="Unpaired Safe"):
        all_entries.extend(gen_entries_unpaired_safe(unpaired_safe[i]))
        if (i+1) % 100 == 0:
            with open(ckpt, 'w') as f: json.dump(all_entries, f, ensure_ascii=False)
    
    # 保存
    with open(args.output, 'w') as f:
        json.dump(all_entries, f, ensure_ascii=False, indent=2)
    print(f"\nDone! Saved {len(all_entries)} entries")


if __name__ == '__main__':
    main()
