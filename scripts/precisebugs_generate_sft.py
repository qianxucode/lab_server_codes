#!/usr/bin/env python3
"""
PreciseBugs SFT数据生成
格式与BigVul SFT完全一致
"""

import json
import os
import argparse
import re
import pandas as pd
from tqdm import tqdm
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


# ============== Instruction模板 (与BigVul完全一致) ==============
INST_FULL = """You are a security expert that is good at static program analysis. Please analyze the following code and indicate your analysis result with one of the options: 
(1) YES: A security vulnerability detected.
(2) NO: No security vulnerability.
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


def generate_response(model, tokenizer, prompt, max_tokens=500):
    """生成响应"""
    messages = [{"role": "system", "content": "You are a security expert specializing in vulnerability analysis. Always respond with valid JSON."}, 
                {"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([text], return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_tokens, temperature=0.2, top_p=0.9, do_sample=True,
                            pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(out[0][len(inputs.input_ids[0]):], skip_special_tokens=True).strip()


def extract_json_from_response(resp):
    """改进的JSON提取"""
    resp = re.sub(r'```json\s*', '', resp)
    resp = re.sub(r'```\s*', '', resp)
    
    try:
        if '{' in resp and '}' in resp:
            start = resp.find('{')
            end = resp.rfind('}') + 1
            json_str = resp[start:end]
            return json.loads(json_str)
    except:
        pass
    
    try:
        vul_line = re.search(r'"?vul_line"?\s*:\s*(\d+)', resp)
        key_elem = re.search(r'"?key_elem"?\s*:\s*"([^"]+)"', resp)
        reason = re.search(r'"?(?:vul_)?reason"?\s*:\s*"([^"]+)"', resp)
        
        if vul_line or key_elem or reason:
            return {
                "vul_line": int(vul_line.group(1)) if vul_line else 1,
                "key_elem": key_elem.group(1) if key_elem else None,
                "reason": reason.group(1) if reason else None
            }
    except:
        pass
    
    return None


def find_key_element_from_code(code):
    """从代码中智能提取关键元素"""
    dangerous_patterns = [
        (r'\b(strcpy|strcat|sprintf|gets|scanf)\s*\(', 'buffer overflow function'),
        (r'\b(malloc|realloc|free)\s*\(', 'memory management'),
        (r'\b(memcpy|memmove|memset)\s*\(', 'memory operation'),
        (r'\bsystem\s*\(', 'command execution'),
        (r'\bexec[a-z]*\s*\(', 'process execution'),
        (r'\bopen\s*\(', 'file operation'),
        (r'\bread\s*\(', 'read operation'),
        (r'\bwrite\s*\(', 'write operation'),
        (r'\brecv\s*\(', 'network receive'),
        (r'\bsend\s*\(', 'network send'),
        (r'\[\s*[a-zA-Z_]\w*\s*\]', 'array access'),
        (r'\*\s*[a-zA-Z_]\w*', 'pointer dereference'),
    ]
    
    lines = code.split('\n')
    for i, line in enumerate(lines[:50], 1):
        for pattern, desc in dangerous_patterns:
            match = re.search(pattern, line)
            if match:
                return i, match.group(0).strip('()[]* '), desc
    
    return 1, "code", "potential security issue"


def analyze_with_llm(model, tokenizer, code, cve_id, max_retries=2):
    """LLM分析漏洞代码"""
    
    prompt = f"""Analyze this code for vulnerabilities and provide a detailed JSON response.

Vulnerability Info:
- CVE: {cve_id}

Code:
{code[:2500]}

You MUST respond with ONLY a valid JSON object in this exact format:
{{"vul_line": <line_number>, "key_elem": "<variable_or_function_name>", "reason": "<detailed_explanation_of_vulnerability>"}}

Important:
- vul_line: The line number where the vulnerability occurs
- key_elem: The specific variable, function, or code element involved
- reason: A detailed explanation of WHY this is vulnerable

Respond with JSON only, no other text:"""
    
    for attempt in range(max_retries):
        resp = generate_response(model, tokenizer, prompt, 500)
        result = extract_json_from_response(resp)
        
        if result and result.get('key_elem') and result.get('key_elem') != 'unknown':
            if result.get('reason') and len(result['reason']) > 10:
                return result
    
    # 智能fallback
    line_num, key_elem, desc = find_key_element_from_code(code)
    return {
        "vul_line": line_num,
        "key_elem": key_elem,
        "reason": f"The code contains a potential vulnerability related to {desc} (CVE: {cve_id})"
    }


def gen_entries_vul(code, analysis):
    """生成漏洞样本的9个entries (与BigVul unpaired_vul一致)"""
    entries = []
    vl = analysis.get('vul_line', 1)
    ke = analysis.get('key_elem', 'code')
    vr = analysis.get('reason', 'vulnerability detected')
    
    # Entry 0: 完整分析
    entries.append({"instruction": INST_FULL, "input": code,
        "output": f"YES: A security vulnerability detected.\nReason:\n1. The vulnerability in target code arises in line {vl}.\n2. Specifically, line {vl} contains `{ke}` Variable/Function. Then the control flow contains the execution path leading to vulnerability. The data flow contains data reaching this point.\n3. First, the vulnerability in line {vl} arises from {vr}. Then, in combination with the control flow and data flow, this can lead to security issues. Finally, this code needs to be fixed."})
    
    # Entry 1: 另一种完整分析格式
    entries.append({"instruction": INST_FULL, "input": code,
        "output": f"YES: A security vulnerability detected.\nReason:\n1. The vulnerability in target code arises in line {vl}.\n2. Specifically, line {vl} contains `{ke}`. The control flow shows how execution reaches this vulnerable point. The data flow traces how untrusted data may reach this location.\n3. First, {vr}. Then, the lack of proper validation allows exploitation. Finally, proper security measures are needed."})
    
    # Entry 2: Diff格式 (只有漏洞代码)
    entries.append({"instruction": "You are a security expert that is good at static program analysis. Please analyze the following vulnerability and corresponding repaired code:\n",
        "input": f"--- vulnerable_code.c\n{code[:1200]}",
        "output": f"A security vulnerability detected reason:\n1. The vulnerability in target code arises in line {vl}.\n2. Specifically, line {vl} contains `{ke}`. The code lacks proper validation.\n3. First, {vr}. The code needs security fixes."})
    
    # Entry 3: 定位
    entries.append({"instruction": INST_LOCATE, "input": code, 
        "output": f"YES: A security vulnerability detected.\nReason:\nThe vulnerability in target code arises in line {vl}."})
    
    # Entry 4: 流分析
    entries.append({"instruction": INST_FLOW, "input": code, 
        "output": f"YES: A security vulnerability detected.\nReason:\nSpecifically, line {vl} contains `{ke}` Variable/Function. Then the control flow contains the path leading to vulnerability. The data flow contains the data reaching this point."})
    
    # Entry 5: 原因解释
    entries.append({"instruction": INST_WHY, "input": code, 
        "output": f"YES: A security vulnerability detected.\nReason:\nFirst, the vulnerability in line {vl} arises from {vr}. Then, in combination with the control flow and data flow, this can be exploited. Finally, this code needs fixing."})
    
    # Entry 6-8: 额外的变体
    entries.append({"instruction": INST_LOCATE, "input": code, 
        "output": f"YES: A security vulnerability detected.\nReason:\nThe vulnerable code is located in line {vl}, involving `{ke}`."})
    entries.append({"instruction": INST_FLOW, "input": code, 
        "output": f"YES: A security vulnerability detected.\nReason:\nThe control flow leads to line {vl} where `{ke}` is used insecurely. The data flow shows potential for exploitation."})
    entries.append({"instruction": INST_WHY, "input": code, 
        "output": f"YES: A security vulnerability detected.\nReason:\n{vr}. This makes the code vulnerable and requires proper security measures."})
    
    return entries


def gen_entries_safe(code):
    """生成安全样本的9个entries (与BigVul unpaired_safe一致)"""
    entries = []
    
    entries.append({"instruction": INST_FULL, "input": code,
        "output": "NO: No security vulnerability.\nReason:\n[Interpretation]:\n1. The code follows secure coding practices.\n2. Specifically, the code contains proper validation and security checks. The control flow ensures safe execution. The data flow is handled securely.\n3. First, the code properly validates inputs and handles edge cases. Then, in combination with the control flow and data flow, no exploitable vulnerabilities are present. Finally, the code is secure."})
    
    entries.append({"instruction": INST_FULL, "input": code,
        "output": "NO: No security vulnerability.\nReason:\n[Interpretation]:\n1. No security vulnerability is detected in the code.\n2. The code implements proper security measures. The control flow does not lead to exploitable paths. The data flow is properly sanitized.\n3. First, the implementation follows secure coding guidelines. Then, proper validation prevents exploitation. Finally, this code is safe."})
    
    entries.append({"instruction": "You are a security expert that is good at static program analysis. Please analyze the following vulnerability and corresponding repaired code:\n",
        "input": f"--- code.c\n{code[:1200]}",
        "output": "No security vulnerability reason:\n[Interpretation]:\n1. The code is secure.\n2. Proper validation and security checks are in place.\n3. The code follows secure coding practices and is not vulnerable."})
    
    entries.append({"instruction": INST_LOCATE, "input": code, 
        "output": "NO: No security vulnerability.\nReason:\nNo vulnerable code detected. The code follows secure practices."})
    entries.append({"instruction": INST_FLOW, "input": code, 
        "output": "NO: No security vulnerability.\nReason:\nThe control flow does not lead to exploitable paths. The data flow is properly handled and validated."})
    entries.append({"instruction": INST_WHY, "input": code, 
        "output": "NO: No security vulnerability.\nReason:\nThe code implements proper security measures and validation. No exploitable vulnerabilities are present."})
    
    entries.append({"instruction": INST_LOCATE, "input": code, 
        "output": "NO: No security vulnerability.\nReason:\nThe code is secure with no vulnerable lines detected."})
    entries.append({"instruction": INST_FLOW, "input": code, 
        "output": "NO: No security vulnerability.\nReason:\nThe control flow is secure. The data flow contains proper validation at all points."})
    entries.append({"instruction": INST_WHY, "input": code, 
        "output": "NO: No security vulnerability.\nReason:\nThe code follows secure coding practices, properly validates inputs, and handles data securely."})
    
    return entries


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_csv', type=str, required=True, help='Input CSV file path')
    parser.add_argument('--output', type=str, required=True, help='Output JSON file path')
    parser.add_argument('--start_idx', type=int, default=0)
    parser.add_argument('--end_idx', type=int, default=-1)
    parser.add_argument('--gpu_id', type=int, default=0)
    parser.add_argument('--model_path', type=str, default='/home/qianxu/PO4Vul/Model/Qwen2.5-Coder-32B-Instruct/Qwen/Qwen2___5-Coder-32B-Instruct')
    parser.add_argument('--load_in_4bit', action='store_true')
    parser.add_argument('--save_every', type=int, default=20)
    args = parser.parse_args()
    
    # 加载数据
    df = pd.read_csv(args.input_csv)
    if args.end_idx == -1:
        args.end_idx = len(df)
    df = df.iloc[args.start_idx:args.end_idx]
    
    vul_count = (df['target'] == 1).sum()
    safe_count = (df['target'] == 0).sum()
    print(f"GPU {args.gpu_id}: Processing [{args.start_idx}:{args.end_idx}], total {len(df)} (漏洞: {vul_count}, 安全: {safe_count})")
    
    # 加载模型 (只有漏洞样本需要LLM分析)
    if vul_count > 0:
        print(f"GPU {args.gpu_id}: Loading model...")
        tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
        load_kw = {"device_map": "auto", "trust_remote_code": True}
        if args.load_in_4bit:
            load_kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True, bnb_4bit_quant_type="nf4")
        else:
            load_kw["torch_dtype"] = torch.bfloat16
        model = AutoModelForCausalLM.from_pretrained(args.model_path, **load_kw)
        model.eval()
        print(f"GPU {args.gpu_id}: Model loaded.")
    else:
        model, tokenizer = None, None
    
    all_entries = []
    success_count = 0
    
    for i, (_, row) in enumerate(tqdm(df.iterrows(), total=len(df), desc=f"GPU{args.gpu_id}")):
        try:
            code = row['processed_func']
            target = row['target']
            cve_id = row.get('data_name', 'unknown')
            
            if target == 1:  # 漏洞样本
                ana = analyze_with_llm(model, tokenizer, code, cve_id)
                entries = gen_entries_vul(code, ana)
                if ana.get('key_elem') and ana['key_elem'] not in ['unknown', 'code']:
                    success_count += 1
            else:  # 安全样本
                entries = gen_entries_safe(code)
            
            all_entries.extend(entries)
            
            if (i + 1) % args.save_every == 0:
                with open(args.output, 'w') as f:
                    json.dump(all_entries, f, ensure_ascii=False, indent=2)
                tqdm.write(f"GPU {args.gpu_id}: Saved {len(all_entries)} entries")
        
        except Exception as e:
            tqdm.write(f"GPU {args.gpu_id}: Error at {i}: {e}")
            continue
    
    # 最终保存
    with open(args.output, 'w') as f:
        json.dump(all_entries, f, ensure_ascii=False, indent=2)
    
    print(f"GPU {args.gpu_id}: Done! Total {len(all_entries)} entries, LLM success: {success_count}")


if __name__ == "__main__":
    main()
