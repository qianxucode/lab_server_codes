#!/usr/bin/env python3
"""
BigVul Reasoning Generation V3 - Parallel Version
支持多GPU并行处理，从指定位置开始处理指定范围的样本

Usage:
    CUDA_VISIBLE_DEVICES=0 python bigvul_generate_reasoning_v3_parallel.py \
        --input_dir /path/to/BigVul_Split \
        --output /path/to/output.json \
        --sample_type paired \
        --start_idx 0 \
        --end_idx 3000 \
        --gpu_id 0
"""

import json
import argparse
import os
from tqdm import tqdm
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

# 9种instruction模板
INSTRUCTIONS = [
    """You are a security expert that is good at static program analysis. Please analyze the following code and indicate your analysis result with one of the options: 
(1) YES: A security vulnerability detected.
(2) NO: No security vulnerability.""",
    
    """You are a security expert that is good at static program analysis. Please analyze the following code and indicate your analysis result with one of the options: 
(1) YES: A security vulnerability detected.
(2) NO: No security vulnerability.""",
    
    """You are a security expert that is good at static program analysis. Please analyze the following vulnerability and corresponding repaired code:""",
    
    """You are a security expert that is good at static program analysis. Please identify any security vulnerability detected in the following code, and specify the lines where they triggered or the fixed code.
(1) YES: A security vulnerability detected.
(2) NO: No security vulnerability.""",
    
    """You are a security expert that is good at static program analysis. Please identify any security vulnerability detected in the following code, and extract the control flow and data flow step by step for target code.
(1) YES: A security vulnerability detected.
(2) NO: No security vulnerability.""",
    
    """You are a security expert that is good at static program analysis. Please identify any security vulnerability detected in the following code, and explain why the vulnerability triggered / does not triggered.
(1) YES: A security vulnerability detected.
(2) NO: No security vulnerability.""",
    
    """You are a security expert that is good at static program analysis. Please identify any security vulnerability detected in the following code, and specify the lines where they triggered or the fixed code.
(1) YES: A security vulnerability detected.
(2) NO: No security vulnerability.""",
    
    """You are a security expert that is good at static program analysis. Please identify any security vulnerability detected in the following code, and extract the control flow and data flow step by step for target code.
(1) YES: A security vulnerability detected.
(2) NO: No security vulnerability.""",
    
    """You are a security expert that is good at static program analysis. Please identify any security vulnerability detected in the following code, and explain why the vulnerability triggered / does not triggered.
(1) YES: A security vulnerability detected.
(2) NO: No security vulnerability.""",
]

SYSTEM_PROMPT = "You are a security expert that is good at static program analysis."

def load_model(model_name, load_in_4bit=True):
    """加载模型"""
    if load_in_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            device_map="auto",
            torch_dtype=torch.bfloat16,
            trust_remote_code=True
        )
    
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    return model, tokenizer

def generate_reasoning(model, tokenizer, code, is_vulnerable):
    """生成reasoning"""
    if is_vulnerable:
        prompt = f"""Analyze this code for security vulnerabilities. The code IS vulnerable.
Provide your analysis in this exact format:
1. The vulnerability in target code arises in line [LINE_NUMBER].
2. Specifically, line [LINE_NUMBER] contains `[VARIABLE/FUNCTION]` Variable/Function. Then the control flow contains [CONTROL_FLOW]. The data flow contains [DATA_FLOW].
3. First, the vulnerability in line [LINE_NUMBER] arises from [ROOT_CAUSE]. Then, in combination with the control flow and data flow, this can lead to security issues. Finally, this code needs to be fixed.

Code:
```
{code[:3000]}
```"""
    else:
        prompt = f"""Analyze this code for security vulnerabilities. The code is SAFE (fixed/secure).
Provide your analysis in this exact format:
[Interpretation]:
1. The fixed code in target code arises in line [LINE_NUMBER].
2. Specifically, the fix contains proper security checks. Then the control flow ensures validation. The data flow is handled securely.
3. First, the fix arises from [FIX_DESCRIPTION]. Then, in combination with the control flow and data flow, this properly addresses the vulnerability. Finally, the code is now secure.

Code:
```
{code[:3000]}
```"""
    
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt}
    ]
    
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([text], return_tensors="pt").to(model.device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=512,
            temperature=0.1,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )
    
    response = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
    return response.strip()

def process_paired_sample(model, tokenizer, sample):
    """处理配对样本，生成9个entries"""
    code_before = sample['code_before']
    code_after = sample['code_after']
    
    # 生成reasoning
    reason_vul = generate_reasoning(model, tokenizer, code_before, True)
    reason_fix = generate_reasoning(model, tokenizer, code_after, False)
    
    # 解析reasoning的三个部分
    def parse_reasoning(reason):
        lines = reason.strip().split('\n')
        parts = ['', '', '']
        current = 0
        for line in lines:
            line = line.strip()
            if line.startswith('1.'):
                parts[0] = line[2:].strip()
                current = 0
            elif line.startswith('2.'):
                parts[1] = line[2:].strip()
                current = 1
            elif line.startswith('3.'):
                parts[2] = line[2:].strip()
                current = 2
            elif current < 3 and line:
                parts[current] += ' ' + line
        return [p.strip() for p in parts]
    
    vul_parts = parse_reasoning(reason_vul)
    fix_parts = parse_reasoning(reason_fix)
    
    entries = []
    
    # Entry 0: 漏洞代码完整分析
    entries.append({
        "instruction": INSTRUCTIONS[0],
        "input": code_before,
        "output": f"YES: A security vulnerability detected.\nReason:\n1. {vul_parts[0]}\n2. {vul_parts[1]}\n3. {vul_parts[2]}"
    })
    
    # Entry 1: 修复代码完整分析
    entries.append({
        "instruction": INSTRUCTIONS[1],
        "input": code_after,
        "output": f"NO: No security vulnerability.\nReason:\n[Interpretation]:\n1. {fix_parts[0]}\n2. {fix_parts[1]}\n3. {fix_parts[2]}"
    })
    
    # Entry 2: Diff分析
    diff_str = f"Before:\n{code_before[:1000]}\n\nAfter:\n{code_after[:1000]}"
    entries.append({
        "instruction": INSTRUCTIONS[2],
        "input": diff_str,
        "output": f"A security vulnerability detected reason:\n1. {vul_parts[0]}\n2. {vul_parts[1]}\n3. {vul_parts[2]}\n\nNo security vulnerability reason:\n[Interpretation]:\n1. {fix_parts[0]}\n2. {fix_parts[1]}\n3. {fix_parts[2]}"
    })
    
    # Entry 3-5: 漏洞代码的loc/ana/int
    for i, part in enumerate(vul_parts):
        entries.append({
            "instruction": INSTRUCTIONS[3 + i],
            "input": code_before,
            "output": f"YES: A security vulnerability detected.\nReason:\n{part}"
        })
    
    # Entry 6-8: 修复代码的loc/ana/int
    for i, part in enumerate(fix_parts):
        entries.append({
            "instruction": INSTRUCTIONS[6 + i],
            "input": code_after,
            "output": f"NO: No security vulnerability.\nReason:\n{part}"
        })
    
    return entries

def process_unpaired_vul_sample(model, tokenizer, sample):
    """处理非配对漏洞样本"""
    code = sample['code_before']
    reason_vul = generate_reasoning(model, tokenizer, code, True)
    vul_parts = parse_reasoning_simple(reason_vul)
    
    entries = []
    
    # 9个entries都是漏洞分析
    entries.append({
        "instruction": INSTRUCTIONS[0],
        "input": code,
        "output": f"YES: A security vulnerability detected.\nReason:\n1. {vul_parts[0]}\n2. {vul_parts[1]}\n3. {vul_parts[2]}"
    })
    entries.append({
        "instruction": INSTRUCTIONS[1],
        "input": code,
        "output": f"YES: A security vulnerability detected.\nReason:\n1. {vul_parts[0]}\n2. {vul_parts[1]}\n3. {vul_parts[2]}"
    })
    entries.append({
        "instruction": INSTRUCTIONS[2],
        "input": code,
        "output": f"A security vulnerability detected reason:\n1. {vul_parts[0]}\n2. {vul_parts[1]}\n3. {vul_parts[2]}"
    })
    
    for i in range(3):
        entries.append({
            "instruction": INSTRUCTIONS[3 + i],
            "input": code,
            "output": f"YES: A security vulnerability detected.\nReason:\n{vul_parts[i]}"
        })
    for i in range(3):
        entries.append({
            "instruction": INSTRUCTIONS[6 + i],
            "input": code,
            "output": f"YES: A security vulnerability detected.\nReason:\n{vul_parts[i]}"
        })
    
    return entries

def process_unpaired_safe_sample(sample):
    """处理非配对安全样本（无需LLM）"""
    code = sample['code_after']
    
    default_reason = "The code follows secure coding practices with proper input validation and error handling."
    entries = []
    
    for i in range(9):
        entries.append({
            "instruction": INSTRUCTIONS[i % len(INSTRUCTIONS)],
            "input": code,
            "output": f"NO: No security vulnerability.\nReason:\n{default_reason}"
        })
    
    return entries

def parse_reasoning_simple(reason):
    """简单解析reasoning"""
    lines = reason.strip().split('\n')
    parts = ['The vulnerability is detected.', 'Control flow and data flow analysis performed.', 'Security issue identified.']
    current = 0
    for line in lines:
        line = line.strip()
        if line.startswith('1.'):
            parts[0] = line[2:].strip()
        elif line.startswith('2.'):
            parts[1] = line[2:].strip()
        elif line.startswith('3.'):
            parts[2] = line[2:].strip()
    return parts

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_dir', type=str, required=True)
    parser.add_argument('--output', type=str, required=True)
    parser.add_argument('--sample_type', type=str, choices=['paired', 'unpaired_vul', 'unpaired_safe'], required=True)
    parser.add_argument('--start_idx', type=int, required=True)
    parser.add_argument('--end_idx', type=int, required=True)
    parser.add_argument('--gpu_id', type=int, required=True)
    parser.add_argument('--model_name', type=str, default="/home/qianxu/PO4Vul/Model/Qwen2.5-Coder-32B-Instruct/Qwen/Qwen2___5-Coder-32B-Instruct")
    parser.add_argument('--load_in_4bit', action='store_true')
    parser.add_argument('--save_every', type=int, default=20)
    args = parser.parse_args()
    
    # 加载数据
    if args.sample_type == 'paired':
        input_file = os.path.join(args.input_dir, 'train_paired.jsonl')
    elif args.sample_type == 'unpaired_vul':
        input_file = os.path.join(args.input_dir, 'train_unpaired_vul.jsonl')
    else:
        input_file = os.path.join(args.input_dir, 'train_unpaired_safe.jsonl')
    
    samples = []
    with open(input_file, 'r') as f:
        for line in f:
            samples.append(json.loads(line))
    
    # 只处理指定范围
    samples = samples[args.start_idx:args.end_idx]
    print(f"GPU {args.gpu_id}: Processing {args.sample_type} samples [{args.start_idx}:{args.end_idx}], total {len(samples)}")
    
    # 加载模型（非safe类型需要）
    if args.sample_type != 'unpaired_safe':
        print(f"GPU {args.gpu_id}: Loading model...")
        model, tokenizer = load_model(args.model_name, args.load_in_4bit)
        print(f"GPU {args.gpu_id}: Model loaded.")
    else:
        model, tokenizer = None, None
    
    # 处理样本
    all_entries = []
    
    for i, sample in enumerate(tqdm(samples, desc=f"GPU{args.gpu_id} {args.sample_type}")):
        try:
            if args.sample_type == 'paired':
                entries = process_paired_sample(model, tokenizer, sample)
            elif args.sample_type == 'unpaired_vul':
                entries = process_unpaired_vul_sample(model, tokenizer, sample)
            else:
                entries = process_unpaired_safe_sample(sample)
            
            all_entries.extend(entries)
            
            # 定期保存
            if (i + 1) % args.save_every == 0:
                with open(args.output, 'w') as f:
                    json.dump(all_entries, f, ensure_ascii=False, indent=2)
                print(f"GPU {args.gpu_id}: Saved {len(all_entries)} entries")
        
        except Exception as e:
            print(f"GPU {args.gpu_id}: Error processing sample {i}: {e}")
            continue
    
    # 最终保存
    with open(args.output, 'w') as f:
        json.dump(all_entries, f, ensure_ascii=False, indent=2)
    
    print(f"GPU {args.gpu_id}: Done! Total {len(all_entries)} entries saved to {args.output}")

if __name__ == "__main__":
    main()
