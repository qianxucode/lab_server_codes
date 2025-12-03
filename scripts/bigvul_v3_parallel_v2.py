#!/usr/bin/env python3
"""
BigVul SFT数据生成 V3.1 - 改进版
改进点：
1. 更好的prompt，要求详细reasoning
2. 添加重试机制
3. 改进JSON解析
4. 智能fallback（使用CWE和summary）
"""

import json
import os
import argparse
import difflib
import re
from tqdm import tqdm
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
    # 移除markdown代码块
    resp = re.sub(r'```json\s*', '', resp)
    resp = re.sub(r'```\s*', '', resp)
    
    # 尝试找到JSON对象
    try:
        # 方法1: 直接找{}
        if '{' in resp and '}' in resp:
            start = resp.find('{')
            end = resp.rfind('}') + 1
            json_str = resp[start:end]
            return json.loads(json_str)
    except:
        pass
    
    # 方法2: 用正则提取关键字段
    try:
        vul_line = re.search(r'"?vul_line"?\s*:\s*(\d+)', resp)
        key_elem = re.search(r'"?key_elem"?\s*:\s*"([^"]+)"', resp)
        reason = re.search(r'"?(?:vul_)?reason"?\s*:\s*"([^"]+)"', resp)
        fix_reason = re.search(r'"?fix_reason"?\s*:\s*"([^"]+)"', resp)
        
        if vul_line or key_elem or reason:
            return {
                "vul_line": int(vul_line.group(1)) if vul_line else 1,
                "key_elem": key_elem.group(1) if key_elem else None,
                "vul_reason": reason.group(1) if reason else None,
                "fix_reason": fix_reason.group(1) if fix_reason else None
            }
    except:
        pass
    
    return None


def find_key_element_from_code(code):
    """从代码中智能提取关键元素"""
    # 常见的危险函数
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
    for i, line in enumerate(lines[:50], 1):  # 检查前50行
        for pattern, desc in dangerous_patterns:
            match = re.search(pattern, line)
            if match:
                return i, match.group(0).strip('()[]* '), desc
    
    return 1, "code", "potential security issue"


def analyze_with_llm_improved(model, tokenizer, code, cwe_id, summary, has_diff=False, diff_text="", max_retries=2):
    """改进的LLM分析函数"""
    
    # 构建更好的prompt
    if has_diff:
        prompt = f"""Analyze this vulnerability fix and provide a detailed JSON response.

Vulnerability Info:
- CWE: {cwe_id}
- Summary: {summary[:200]}

Code Diff (before -> after):
{diff_text[:2000]}

You MUST respond with ONLY a valid JSON object in this exact format:
{{"vul_line": <line_number>, "key_elem": "<variable_or_function_name>", "vul_reason": "<detailed_explanation_of_vulnerability>", "fix_reason": "<how_the_fix_addresses_the_issue>"}}

Important:
- vul_line: The line number where the vulnerability occurs
- key_elem: The specific variable, function, or code element involved
- vul_reason: A detailed explanation of WHY this is vulnerable (based on the CWE and code)
- fix_reason: How the fix addresses the vulnerability

Respond with JSON only, no other text:"""
    else:
        prompt = f"""Analyze this code for vulnerabilities and provide a detailed JSON response.

Vulnerability Info:
- CWE: {cwe_id}
- Summary: {summary[:200]}

Code:
{code[:2500]}

You MUST respond with ONLY a valid JSON object in this exact format:
{{"vul_line": <line_number>, "key_elem": "<variable_or_function_name>", "reason": "<detailed_explanation_of_vulnerability>"}}

Important:
- vul_line: The line number where the vulnerability occurs
- key_elem: The specific variable, function, or code element involved
- reason: A detailed explanation of WHY this is vulnerable (based on the CWE and code)

Respond with JSON only, no other text:"""
    
    # 重试机制
    for attempt in range(max_retries):
        resp = generate_response(model, tokenizer, prompt, 500)
        result = extract_json_from_response(resp)
        
        if result and result.get('key_elem') and result.get('key_elem') != 'unknown':
            # 验证结果有效
            if has_diff:
                if result.get('vul_reason') and len(result['vul_reason']) > 10:
                    return result
            else:
                if result.get('reason') and len(result['reason']) > 10:
                    return result
    
    # 智能fallback：使用代码分析和CWE信息
    line_num, key_elem, desc = find_key_element_from_code(code)
    
    # 使用summary和CWE生成更好的reasoning
    if summary and len(summary) > 10:
        vul_reason = summary[:300]
    elif cwe_id:
        vul_reason = f"The code contains a {cwe_id} vulnerability related to {desc}"
    else:
        vul_reason = f"The code contains a potential vulnerability related to {desc}"
    
    return {
        "vul_line": line_num,
        "key_elem": key_elem,
        "reason": vul_reason,
        "vul_reason": vul_reason,
        "fix_reason": f"The fix addresses the {desc} issue by adding proper validation and security checks"
    }


def gen_entries_paired(item, analysis):
    """生成配对样本的9个entries"""
    entries = []
    vl = analysis.get('vul_line', 1)
    ke = analysis.get('key_elem', 'code')
    vr = analysis.get('vul_reason', analysis.get('reason', 'security vulnerability'))
    fr = analysis.get('fix_reason', 'security fix applied')
    cb, ca = item['code_before'], item['code_after']
    
    entries.append({"instruction": INST_FULL, "input": cb,
        "output": f"YES: A security vulnerability detected.\nReason:\n1. The vulnerability in target code arises in line {vl}.\n2. Specifically, line {vl} contains `{ke}` Variable/Function. Then the control flow contains the execution path leading to vulnerability. The data flow contains data reaching this point.\n3. First, the vulnerability in line {vl} arises from {vr}. Then, in combination with the control flow and data flow, this can lead to security issues. Finally, this code needs to be fixed."})
    
    entries.append({"instruction": INST_FULL, "input": ca,
        "output": f"NO: No security vulnerability.\nReason:\n[Interpretation]:\n1. The fixed code in target code arises in line {vl}.\n2. Specifically, the fix contains proper security checks. Then the control flow ensures validation. The data flow is handled securely.\n3. First, the fix arises from {fr}. Then, in combination with the control flow and data flow, this properly addresses the vulnerability. Finally, the code is now secure."})
    
    diff_in = f"--- fix_before.c\n+++ fix_after.c\n{cb[:800]}\n---\n{ca[:800]}"
    entries.append({"instruction": INST_DIFF, "input": diff_in,
        "output": f"A security vulnerability detected reason:\n1. The vulnerability in target code arises in line {vl}.\n2. Specifically, line {vl} contains `{ke}`. The control flow and data flow lead to vulnerability.\n3. First, the vulnerability arises from {vr}.\nNo security vulnerability reason:\n[Interpretation]:\n1. The fixed code addresses the issue.\n2. The fix ensures proper validation.\n3. First, the fix arises from {fr}. The vulnerability is resolved."})
    
    entries.append({"instruction": INST_LOCATE, "input": cb, "output": f"YES: A security vulnerability detected.\nReason:\nThe vulnerability in target code arises in line {vl}."})
    entries.append({"instruction": INST_FLOW, "input": cb, "output": f"YES: A security vulnerability detected.\nReason:\nSpecifically, line {vl} contains `{ke}` Variable/Function. Then the control flow contains the path leading to vulnerability. The data flow contains the data reaching this point."})
    entries.append({"instruction": INST_WHY, "input": cb, "output": f"YES: A security vulnerability detected.\nReason:\nFirst, the vulnerability in line {vl} arises from {vr}. Then, in combination with the control flow and data flow, this can be exploited. Finally, this code needs fixing."})
    
    entries.append({"instruction": INST_LOCATE, "input": ca, "output": f"NO: No security vulnerability.\nReason:\nThe fixed code in target code arises in line {vl}."})
    entries.append({"instruction": INST_FLOW, "input": ca, "output": f"NO: No security vulnerability.\nReason:\nSpecifically, the fix contains proper security measures. The control flow ensures validation. The data flow is handled securely."})
    entries.append({"instruction": INST_WHY, "input": ca, "output": f"NO: No security vulnerability.\nReason:\nFirst, the fix arises from {fr}. Then, the vulnerability is properly addressed. Finally, the code is now secure."})
    
    return entries


def gen_entries_unpaired_vul(item, analysis):
    """生成非配对漏洞样本的9个entries"""
    entries = []
    vl = analysis.get('vul_line', 1)
    ke = analysis.get('key_elem', 'code')
    vr = analysis.get('reason', 'vulnerability detected')
    code = item['code']
    
    entries.append({"instruction": INST_FULL, "input": code,
        "output": f"YES: A security vulnerability detected.\nReason:\n1. The vulnerability in target code arises in line {vl}.\n2. Specifically, line {vl} contains `{ke}` Variable/Function. Then the control flow contains the execution path leading to vulnerability. The data flow contains data reaching this point.\n3. First, the vulnerability in line {vl} arises from {vr}. Then, in combination with the control flow and data flow, this can lead to security issues. Finally, this code needs to be fixed."})
    
    entries.append({"instruction": INST_FULL, "input": code,
        "output": f"YES: A security vulnerability detected.\nReason:\n1. The vulnerability in target code arises in line {vl}.\n2. Specifically, line {vl} contains `{ke}`. The control flow shows how execution reaches this vulnerable point. The data flow traces how untrusted data may reach this location.\n3. First, {vr}. Then, the lack of proper validation allows exploitation. Finally, proper security measures are needed."})
    
    entries.append({"instruction": INST_DIFF, "input": f"--- vulnerable_code.c\n{code[:1200]}",
        "output": f"A security vulnerability detected reason:\n1. The vulnerability in target code arises in line {vl}.\n2. Specifically, line {vl} contains `{ke}`. The code lacks proper validation.\n3. First, {vr}. The code needs security fixes."})
    
    entries.append({"instruction": INST_LOCATE, "input": code, "output": f"YES: A security vulnerability detected.\nReason:\nThe vulnerability in target code arises in line {vl}."})
    entries.append({"instruction": INST_FLOW, "input": code, "output": f"YES: A security vulnerability detected.\nReason:\nSpecifically, line {vl} contains `{ke}` Variable/Function. Then the control flow contains the path leading to vulnerability. The data flow contains the data reaching this point."})
    entries.append({"instruction": INST_WHY, "input": code, "output": f"YES: A security vulnerability detected.\nReason:\nFirst, the vulnerability in line {vl} arises from {vr}. Then, in combination with the control flow and data flow, this can be exploited. Finally, this code needs fixing."})
    
    entries.append({"instruction": INST_LOCATE, "input": code, "output": f"YES: A security vulnerability detected.\nReason:\nThe vulnerable code is located in line {vl}, involving `{ke}`."})
    entries.append({"instruction": INST_FLOW, "input": code, "output": f"YES: A security vulnerability detected.\nReason:\nThe control flow leads to line {vl} where `{ke}` is used insecurely. The data flow shows potential for exploitation."})
    entries.append({"instruction": INST_WHY, "input": code, "output": f"YES: A security vulnerability detected.\nReason:\n{vr}. This makes the code vulnerable and requires proper security measures."})
    
    return entries


def gen_entries_unpaired_safe(item):
    """生成非配对安全样本的9个entries"""
    entries = []
    code = item['code']
    
    entries.append({"instruction": INST_FULL, "input": code,
        "output": "NO: No security vulnerability.\nReason:\n[Interpretation]:\n1. The code follows secure coding practices.\n2. Specifically, the code contains proper validation and security checks. The control flow ensures safe execution. The data flow is handled securely.\n3. First, the code properly validates inputs and handles edge cases. Then, in combination with the control flow and data flow, no exploitable vulnerabilities are present. Finally, the code is secure."})
    
    entries.append({"instruction": INST_FULL, "input": code,
        "output": "NO: No security vulnerability.\nReason:\n[Interpretation]:\n1. No security vulnerability is detected in the code.\n2. The code implements proper security measures. The control flow does not lead to exploitable paths. The data flow is properly sanitized.\n3. First, the implementation follows secure coding guidelines. Then, proper validation prevents exploitation. Finally, this code is safe."})
    
    entries.append({"instruction": INST_DIFF, "input": f"--- code.c\n{code[:1200]}",
        "output": "No security vulnerability reason:\n[Interpretation]:\n1. The code is secure.\n2. Proper validation and security checks are in place.\n3. The code follows secure coding practices and is not vulnerable."})
    
    entries.append({"instruction": INST_LOCATE, "input": code, "output": "NO: No security vulnerability.\nReason:\nNo vulnerable code detected. The code follows secure practices."})
    entries.append({"instruction": INST_FLOW, "input": code, "output": "NO: No security vulnerability.\nReason:\nThe control flow does not lead to exploitable paths. The data flow is properly handled and validated."})
    entries.append({"instruction": INST_WHY, "input": code, "output": "NO: No security vulnerability.\nReason:\nThe code implements proper security measures and validation. No exploitable vulnerabilities are present."})
    
    entries.append({"instruction": INST_LOCATE, "input": code, "output": "NO: No security vulnerability.\nReason:\nThe code is secure with no vulnerable lines detected."})
    entries.append({"instruction": INST_FLOW, "input": code, "output": "NO: No security vulnerability.\nReason:\nThe control flow is secure. The data flow contains proper validation at all points."})
    entries.append({"instruction": INST_WHY, "input": code, "output": "NO: No security vulnerability.\nReason:\nThe code follows secure coding practices, properly validates inputs, and handles data securely."})
    
    return entries


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_dir', type=str, required=True)
    parser.add_argument('--output', type=str, required=True)
    parser.add_argument('--sample_type', type=str, choices=['paired', 'unpaired_vul', 'unpaired_safe'], required=True)
    parser.add_argument('--start_idx', type=int, required=True)
    parser.add_argument('--end_idx', type=int, required=True)
    parser.add_argument('--gpu_id', type=int, required=True)
    parser.add_argument('--model_path', type=str, default='/home/qianxu/PO4Vul/Model/Qwen2.5-Coder-32B-Instruct/Qwen/Qwen2___5-Coder-32B-Instruct')
    parser.add_argument('--load_in_4bit', action='store_true')
    parser.add_argument('--save_every', type=int, default=20)
    args = parser.parse_args()
    
    # 加载数据
    if args.sample_type == 'paired':
        data = load_jsonl(os.path.join(args.input_dir, 'train_paired.jsonl'))
    elif args.sample_type == 'unpaired_vul':
        data = load_jsonl(os.path.join(args.input_dir, 'train_unpaired_vul.jsonl'))
    else:
        data = load_jsonl(os.path.join(args.input_dir, 'train_unpaired_safe.jsonl'))
    
    data = data[args.start_idx:args.end_idx]
    print(f"GPU {args.gpu_id}: Processing {args.sample_type} [{args.start_idx}:{args.end_idx}], total {len(data)}")
    
    # 加载模型
    if args.sample_type != 'unpaired_safe':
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
    fallback_count = 0
    
    for i, item in enumerate(tqdm(data, desc=f"GPU{args.gpu_id} {args.sample_type}")):
        try:
            if args.sample_type == 'paired':
                diff = '\n'.join(difflib.unified_diff(
                    item['code_before'].splitlines(), 
                    item['code_after'].splitlines(), lineterm=''))
                ana = analyze_with_llm_improved(model, tokenizer, item['code_before'], 
                    item.get('cwe_id',''), item.get('summary',''), True, diff)
                entries = gen_entries_paired(item, ana)
                
                # 统计
                if ana.get('key_elem') and ana['key_elem'] not in ['unknown', 'code']:
                    success_count += 1
                else:
                    fallback_count += 1
                    
            elif args.sample_type == 'unpaired_vul':
                ana = analyze_with_llm_improved(model, tokenizer, item['code'],
                    item.get('cwe_id',''), item.get('summary',''), False)
                entries = gen_entries_unpaired_vul(item, ana)
            else:
                entries = gen_entries_unpaired_safe(item)
            
            all_entries.extend(entries)
            
            if (i + 1) % args.save_every == 0:
                with open(args.output, 'w') as f:
                    json.dump(all_entries, f, ensure_ascii=False, indent=2)
                tqdm.write(f"GPU {args.gpu_id}: Saved {len(all_entries)} entries (LLM success: {success_count}, fallback: {fallback_count})")
        
        except Exception as e:
            tqdm.write(f"GPU {args.gpu_id}: Error at {i}: {e}")
            continue
    
    # 最终保存
    with open(args.output, 'w') as f:
        json.dump(all_entries, f, ensure_ascii=False, indent=2)
    
    print(f"GPU {args.gpu_id}: Done! Total {len(all_entries)} entries")
    print(f"GPU {args.gpu_id}: LLM success: {success_count}, Smart fallback: {fallback_count}")


if __name__ == "__main__":
    main()
