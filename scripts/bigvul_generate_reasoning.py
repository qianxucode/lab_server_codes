#!/usr/bin/env python3
"""
使用Qwen2.5-Coder-32B为BigVul数据集生成reasoning
输出格式与explain_data_train_2_output_all.json兼容
"""

import json
import os
import argparse
from tqdm import tqdm
from typing import List, Dict
import torch

# vLLM for efficient inference
from vllm import LLM, SamplingParams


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
3. First, the vulnerability arises from [explanation]. Then, in combination with the control flow and data flow, [impact explanation]. Finally, [conclusion].
"""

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
3. First, the fixed reason arises from [explanation]. Then, in combination with the control flow and data flow, [security improvement]. Finally, [conclusion].
"""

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
3. First, the vulnerability arises from [explanation]. Then, in combination with the control flow and data flow, [impact explanation]. Finally, [conclusion].
"""


def load_data(input_path: str) -> List[Dict]:
    """加载JSONL数据"""
    data = []
    with open(input_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data


def create_prompts_for_batch(batch: List[Dict]) -> List[str]:
    """为一批数据创建prompts"""
    prompts = []
    for item in batch:
        # 漏洞代码分析（code_before）
        if item.get('cwe_id') and item['cwe_id'] != 'nan' and item.get('summary'):
            vul_prompt = VUL_ANALYSIS_WITH_CWE_PROMPT.format(
                cwe_id=item['cwe_id'],
                summary=item.get('summary', '')[:300],
                code=item['code_before'][:4000]  # 限制代码长度
            )
        else:
            vul_prompt = VUL_ANALYSIS_PROMPT.format(code=item['code_before'][:4000])
        
        # 安全代码分析（code_after）
        safe_prompt = SAFE_ANALYSIS_PROMPT.format(code=item['code_after'][:4000])
        
        prompts.extend([vul_prompt, safe_prompt])
    
    return prompts


def generate_sft_entries(item: Dict, vul_response: str, safe_response: str) -> List[Dict]:
    """生成SFT训练数据格式的entries，与explain_data_train_2_output_all.json兼容"""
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
    parser.add_argument('--batch_size', type=int, default=8,
                        help='Batch size for inference')
    parser.add_argument('--max_tokens', type=int, default=1024,
                        help='Max tokens for generation')
    parser.add_argument('--tensor_parallel_size', type=int, default=4,
                        help='Number of GPUs for tensor parallelism')
    parser.add_argument('--max_samples', type=int, default=None,
                        help='Max samples to process (for testing)')
    parser.add_argument('--resume_from', type=int, default=0,
                        help='Resume from sample index')
    args = parser.parse_args()
    
    print(f"Loading model from {args.model_path}...")
    print(f"Using {args.tensor_parallel_size} GPUs for tensor parallelism")
    
    # 初始化vLLM
    llm = LLM(
        model=args.model_path,
        tensor_parallel_size=args.tensor_parallel_size,
        trust_remote_code=True,
        max_model_len=8192,
        gpu_memory_utilization=0.90
    )
    
    sampling_params = SamplingParams(
        temperature=0.7,
        top_p=0.9,
        max_tokens=args.max_tokens,
        stop=["```", "\n\n\n"]  # 防止生成过多内容
    )
    
    # 加载数据
    print(f"Loading data from {args.input}...")
    data = load_data(args.input)
    
    if args.max_samples:
        data = data[:args.max_samples]
    
    if args.resume_from > 0:
        data = data[args.resume_from:]
        print(f"Resuming from index {args.resume_from}")
    
    print(f"Processing {len(data)} samples...")
    
    # 处理数据
    all_sft_entries = []
    
    # 加载已有结果（用于断点续传）
    if os.path.exists(args.output) and args.resume_from > 0:
        with open(args.output, 'r', encoding='utf-8') as f:
            all_sft_entries = json.load(f)
        print(f"Loaded {len(all_sft_entries)} existing entries")
    
    # 批量处理
    for i in tqdm(range(0, len(data), args.batch_size), desc="Generating"):
        batch = data[i:i + args.batch_size]
        
        # 创建prompts（每个样本2个prompt：vul和safe）
        prompts = create_prompts_for_batch(batch)
        
        # 生成响应
        try:
            outputs = llm.generate(prompts, sampling_params)
            responses = [output.outputs[0].text for output in outputs]
        except Exception as e:
            print(f"Error at batch {i}: {e}")
            continue
        
        # 处理响应
        for j, item in enumerate(batch):
            vul_response = responses[j * 2]
            safe_response = responses[j * 2 + 1]
            
            # 确保响应格式正确
            if not vul_response.startswith("YES"):
                vul_response = "YES: A security vulnerability detected.\nReason:\n" + vul_response
            if not safe_response.startswith("NO"):
                safe_response = "NO: No security vulnerability.\nReason:\n" + safe_response
            
            # 生成SFT entries
            entries = generate_sft_entries(item, vul_response, safe_response)
            all_sft_entries.extend(entries)
        
        # 每100批保存一次checkpoint
        if (i // args.batch_size) % 100 == 0 and i > 0:
            checkpoint_path = args.output.replace('.json', f'_checkpoint_{i}.json')
            with open(checkpoint_path, 'w', encoding='utf-8') as f:
                json.dump(all_sft_entries, f, ensure_ascii=False, indent=2)
            print(f"Checkpoint saved: {checkpoint_path}")
    
    # 保存最终结果
    print(f"Saving {len(all_sft_entries)} entries to {args.output}...")
    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(all_sft_entries, f, ensure_ascii=False, indent=2)
    
    print("Done!")


if __name__ == '__main__':
    main()
