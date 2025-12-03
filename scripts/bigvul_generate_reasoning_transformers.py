#!/usr/bin/env python3
"""
使用Qwen2.5-Coder-32B为BigVul数据集生成reasoning (Transformers版本)
输出格式与explain_data_train_2_output_all.json兼容
"""

import json
import os
import argparse
from tqdm import tqdm
from typing import List, Dict
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


# 系统指令
SYS_INST = """You are a security expert that is good at static program analysis. Please analyze the following code and indicate your analysis result with one of the options: 
(1) YES: A security vulnerability detected.
(2) NO: No security vulnerability.
"""

# 漏洞代码分析prompt模板
VUL_ANALYSIS_PROMPT = """Analyze the following C/C++ code for security vulnerabilities.

Code:
```c
{code}
```

If there is a vulnerability, explain:
1. Which line contains the vulnerability
2. What specific variables/functions are involved and analyze the control flow and data flow
3. Explain why this leads to a security vulnerability and its potential impact

Format your response as:
YES: A security vulnerability detected.
Reason:
1. The vulnerability in target code arises in line X.
2. Specifically, line X contains [variable/function]. Then the control flow contains [description]. The data flow contains [description].
3. First, the vulnerability arises from [explanation]. Then, in combination with the control flow and data flow, [impact explanation]. Finally, [conclusion]."""

# 安全代码分析prompt模板
SAFE_ANALYSIS_PROMPT = """Analyze the following C/C++ code for security vulnerabilities.

Code:
```c
{code}
```

If the code is safe (no vulnerability), explain:
1. Which line implements the security fix
2. What specific variables/functions are involved and analyze the control flow and data flow
3. Explain why this fix prevents the vulnerability

Format your response as:
NO: No security vulnerability.
Reason:
[Interpretation]:
1. The fixed code in target code arises in line X.
2. Specifically, line X contains [variable/function]. Then the control flow contains [description]. The data flow contains [description].
3. First, the fixed reason arises from [explanation]. Then, in combination with the control flow and data flow, [security improvement]. Finally, [conclusion]."""

# 带CWE信息的漏洞分析prompt
VUL_ANALYSIS_WITH_CWE_PROMPT = """Analyze the following C/C++ code for security vulnerabilities.
CWE Category: {cwe_id}
CVE Description: {summary}

Code:
```c
{code}
```

Based on the CWE category and CVE information, explain:
1. Which line contains the vulnerability
2. What specific variables/functions are involved and analyze the control flow and data flow
3. Explain why this leads to a security vulnerability and its potential impact

Format your response as:
YES: A security vulnerability detected.
Reason:
1. The vulnerability in target code arises in line X.
2. Specifically, line X contains [variable/function]. Then the control flow contains [description]. The data flow contains [description].
3. First, the vulnerability arises from [explanation]. Then, in combination with the control flow and data flow, [impact explanation]. Finally, [conclusion]."""


def load_data(input_path: str) -> List[Dict]:
    """加载JSONL数据"""
    data = []
    with open(input_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data


def generate_response(model, tokenizer, prompt: str, max_new_tokens: int = 1024) -> str:
    """使用模型生成响应"""
    messages = [
        {"role": "system", "content": "You are a security expert specializing in code vulnerability analysis."},
        {"role": "user", "content": prompt}
    ]
    
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    
    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)
    
    with torch.no_grad():
        generated_ids = model.generate(
            **model_inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.7,
            top_p=0.9,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    
    generated_ids = [
        output_ids[len(input_ids):] 
        for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
    ]
    
    response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
    return response.strip()


def generate_sft_entries(item: Dict, vul_response: str, safe_response: str) -> List[Dict]:
    """生成SFT训练数据格式的entries"""
    entries = []
    
    # Entry 1: 漏洞代码检测（code_before -> YES）
    entries.append({
        "instruction": SYS_INST,
        "input": item['code_before'],
        "output": vul_response
    })
    
    # Entry 2: 安全代码检测（code_after -> NO）
    entries.append({
        "instruction": SYS_INST,
        "input": item['code_after'],
        "output": safe_response
    })
    
    # Entry 3: Diff分析
    diff_instruction = "You are a security expert that is good at static program analysis. Please analyze the following vulnerability and corresponding repaired code:\n"
    diff_input = f"--- fix_before.c\n+++ fix_after.c\n{item['code_before'][:2000]}\n---\n{item['code_after'][:2000]}"
    diff_output = f"A security vulnerability detected reason:\n{vul_response.replace('YES: A security vulnerability detected.', '').strip()}\n\nNo security vulnerability reason:\n{safe_response.replace('NO: No security vulnerability.', '').strip()}"
    
    entries.append({
        "instruction": diff_instruction,
        "input": diff_input,
        "output": diff_output
    })
    
    return entries


def main():
    parser = argparse.ArgumentParser(description='Generate reasoning for BigVul using Qwen2.5-Coder-32B')
    parser.add_argument('--input', type=str, required=True,
                        help='Input JSONL file (e.g., bigvul_train.jsonl)')
    parser.add_argument('--output', type=str, required=True,
                        help='Output JSON file (SFT format)')
    parser.add_argument('--model_path', type=str,
                        default='/home/qianxu/PO4Vul/Model/Qwen2.5-Coder-32B-Instruct/Qwen/Qwen2___5-Coder-32B-Instruct',
                        help='Path to Qwen2.5-Coder-32B model')
    parser.add_argument('--max_tokens', type=int, default=1024,
                        help='Max tokens for generation')
    parser.add_argument('--max_samples', type=int, default=None,
                        help='Max samples to process (for testing)')
    parser.add_argument('--resume_from', type=int, default=0,
                        help='Resume from sample index')
    parser.add_argument('--save_every', type=int, default=50,
                        help='Save checkpoint every N samples')
    parser.add_argument('--load_in_4bit', action='store_true',
                        help='Load model in 4-bit quantization (requires bitsandbytes)')
    parser.add_argument('--load_in_8bit', action='store_true',
                        help='Load model in 8-bit quantization (requires bitsandbytes)')
    args = parser.parse_args()
    
    # 获取可用GPU
    available_gpus = torch.cuda.device_count()
    print(f"Available GPUs: {available_gpus}")
    
    print(f"Loading model from {args.model_path}...")
    
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        trust_remote_code=True
    )
    
    # 配置量化参数
    load_kwargs = {
        "device_map": "auto",
        "trust_remote_code": True,
    }
    
    if args.load_in_4bit:
        print("Loading model in 4-bit quantization...")
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4"
        )
        load_kwargs["quantization_config"] = quantization_config
    elif args.load_in_8bit:
        print("Loading model in 8-bit quantization...")
        quantization_config = BitsAndBytesConfig(
            load_in_8bit=True
        )
        load_kwargs["quantization_config"] = quantization_config
    else:
        load_kwargs["torch_dtype"] = torch.bfloat16
    
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        **load_kwargs
    )
    model.eval()
    
    print(f"Model loaded. Device map: {model.hf_device_map if hasattr(model, 'hf_device_map') else 'auto'}")
    
    # 加载数据
    print(f"Loading data from {args.input}...")
    data = load_data(args.input)
    
    if args.max_samples:
        data = data[:args.max_samples]
    
    print(f"Total samples to process: {len(data)}")
    
    # 加载已有结果（用于断点续传）
    all_sft_entries = []
    start_idx = 0
    
    if args.resume_from > 0:
        checkpoint_path = args.output.replace('.json', f'_checkpoint.json')
        if os.path.exists(checkpoint_path):
            with open(checkpoint_path, 'r', encoding='utf-8') as f:
                all_sft_entries = json.load(f)
            start_idx = args.resume_from
            print(f"Loaded {len(all_sft_entries)} existing entries, resuming from {start_idx}")
    
    # 逐样本处理
    for i in tqdm(range(start_idx, len(data)), desc="Generating reasoning"):
        item = data[i]
        
        try:
            # 生成漏洞代码分析
            if item.get('cwe_id') and item['cwe_id'] != 'nan' and item.get('summary'):
                vul_prompt = VUL_ANALYSIS_WITH_CWE_PROMPT.format(
                    cwe_id=item['cwe_id'],
                    summary=item.get('summary', '')[:300],
                    code=item['code_before'][:4000]
                )
            else:
                vul_prompt = VUL_ANALYSIS_PROMPT.format(code=item['code_before'][:4000])
            
            vul_response = generate_response(model, tokenizer, vul_prompt, args.max_tokens)
            
            # 生成安全代码分析
            safe_prompt = SAFE_ANALYSIS_PROMPT.format(code=item['code_after'][:4000])
            safe_response = generate_response(model, tokenizer, safe_prompt, args.max_tokens)
            
            # 确保响应格式正确
            if not vul_response.startswith("YES"):
                vul_response = "YES: A security vulnerability detected.\nReason:\n" + vul_response
            if not safe_response.startswith("NO"):
                safe_response = "NO: No security vulnerability.\nReason:\n" + safe_response
            
            # 生成SFT entries
            entries = generate_sft_entries(item, vul_response, safe_response)
            all_sft_entries.extend(entries)
            
        except Exception as e:
            print(f"\nError at sample {i}: {e}")
            continue
        
        # 定期保存checkpoint
        if (i + 1) % args.save_every == 0:
            checkpoint_path = args.output.replace('.json', f'_checkpoint.json')
            with open(checkpoint_path, 'w', encoding='utf-8') as f:
                json.dump(all_sft_entries, f, ensure_ascii=False, indent=2)
            print(f"\nCheckpoint saved at sample {i + 1}: {len(all_sft_entries)} entries")
    
    # 保存最终结果
    print(f"\nSaving {len(all_sft_entries)} entries to {args.output}...")
    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(all_sft_entries, f, ensure_ascii=False, indent=2)
    
    print("Done!")


if __name__ == '__main__':
    main()
