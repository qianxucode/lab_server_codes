#!/usr/bin/env python3
"""
使用Qwen2.5-Coder-32B为BigVul数据集生成reasoning (改进版V2)
修复了输出格式矛盾的问题
"""

import json
import os
import argparse
from tqdm import tqdm
from typing import List, Dict
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


# ============== 改进的Prompt模板 ==============

# 系统指令
SYS_INST = """You are a security expert that is good at static program analysis. Please analyze the following code and indicate your analysis result with one of the options: 
(1) YES: A security vulnerability detected.
(2) NO: No security vulnerability.
"""

# Few-shot示例 - 漏洞代码
FEWSHOT_VUL_CODE = """long ssl_get_algorithm2(SSL *s)
{
    long alg2 = s->s3->tmp.new_cipher->algorithm2;
    if (TLS1_get_version(s) >= TLS1_2_VERSION &&
        alg2 == (SSL_HANDSHAKE_MAC_DEFAULT|TLS1_PRF))
        return SSL_HANDSHAKE_MAC_SHA256 | TLS1_PRF_SHA256;
    return alg2;
}"""

FEWSHOT_VUL_RESPONSE = """YES: A security vulnerability detected.
Reason:
1. The vulnerability in target code arises in line 4.
2. Specifically, line 4 contains `TLS1_get_version(s)` Variable/Function. Then the control flow contains a conditional check to determine if the TLS version is greater than or equal to TLS1_2_VERSION. The data flow contains the version number obtained from the `TLS1_get_version` function which is compared against TLS1_2_VERSION.
3. First, the vulnerability in line 4 arises from how `TLS1_get_version(s)` is called to obtain the version number from the SSL structure `s`. Then, in combination with the control flow and data flow, the incorrect version number from the SSL structure can lead to improper handling of TLS 1.2 specific algorithms, causing a denial of service via crafted traffic. Finally, this code highlights the risk of using potentially inaccurate version information."""

# Few-shot示例 - 安全代码
FEWSHOT_SAFE_CODE = """long ssl_get_algorithm2(SSL *s)
{
    long alg2 = s->s3->tmp.new_cipher->algorithm2;
    if (s->method->version == TLS1_2_VERSION &&
        alg2 == (SSL_HANDSHAKE_MAC_DEFAULT|TLS1_PRF))
        return SSL_HANDSHAKE_MAC_SHA256 | TLS1_PRF_SHA256;
    return alg2;
}"""

FEWSHOT_SAFE_RESPONSE = """NO: No security vulnerability.
Reason:
1. The fixed code in target code arises in line 4.
2. Specifically, line 4 contains `s->method->version` Variable. Then the control flow contains a conditional check to determine if the version is TLS1_2_VERSION. The data flow contains the retrieval of version from `s->method->version`.
3. First, the fix arises from changing the version check from `TLS1_get_version(s)` to `s->method->version`. Then, in combination with the control flow and data flow, this change ensures that the correct version is used for determining TLS 1.2 algorithms, preventing the use of inaccurate version information. Finally, this code correctly uses the SSL_METHOD structure for version information."""

# 漏洞代码分析prompt（带few-shot）
VUL_ANALYSIS_PROMPT = """You are analyzing VULNERABLE code that contains a security flaw.

## Example:
Code:
```c
{fewshot_vul_code}
```

Analysis:
{fewshot_vul_response}

## Now analyze this VULNERABLE code:
CWE Category: {cwe_id}
CVE Summary: {summary}

Code:
```c
{code}
```

IMPORTANT: This code IS VULNERABLE. Your response MUST start with "YES: A security vulnerability detected." and explain the vulnerability. DO NOT say "NO" anywhere in your response.

Provide your analysis in this exact format:
YES: A security vulnerability detected.
Reason:
1. The vulnerability in target code arises in line [X].
2. Specifically, line [X] contains [variable/function]. Then the control flow contains [description]. The data flow contains [description].
3. First, the vulnerability arises from [explanation]. Then, in combination with the control flow and data flow, [impact]. Finally, [conclusion]."""

# 安全代码分析prompt（带few-shot）
SAFE_ANALYSIS_PROMPT = """You are analyzing FIXED/SAFE code that has no security vulnerability.

## Example:
Code:
```c
{fewshot_safe_code}
```

Analysis:
{fewshot_safe_response}

## Now analyze this FIXED/SAFE code:

Code:
```c
{code}
```

IMPORTANT: This code is SAFE (already fixed). Your response MUST start with "NO: No security vulnerability." and explain why the fix works. DO NOT say "YES" anywhere in your response.

Provide your analysis in this exact format:
NO: No security vulnerability.
Reason:
1. The fixed code in target code arises in line [X].
2. Specifically, line [X] contains [variable/function]. Then the control flow contains [description]. The data flow contains [description].
3. First, the fix arises from [explanation]. Then, in combination with the control flow and data flow, [security improvement]. Finally, [conclusion]."""


def load_data(input_path: str) -> List[Dict]:
    """加载JSONL数据"""
    data = []
    with open(input_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data


def generate_response(model, tokenizer, prompt: str, max_new_tokens: int = 800) -> str:
    """使用模型生成响应"""
    messages = [
        {"role": "system", "content": "You are a security expert specializing in code vulnerability analysis. Follow the output format exactly as specified."},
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
            temperature=0.3,  # 降低温度，使输出更确定性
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


def fix_response_format(response: str, is_vulnerable: bool) -> str:
    """修复响应格式，确保YES/NO一致"""
    if is_vulnerable:
        # 确保漏洞代码响应以YES开头
        if not response.startswith("YES"):
            response = "YES: A security vulnerability detected.\nReason:\n" + response
        # 移除任何"NO:"开头的行（防止矛盾）
        lines = response.split('\n')
        lines = [l for l in lines if not l.strip().startswith("NO:")]
        response = '\n'.join(lines)
    else:
        # 确保安全代码响应以NO开头
        if not response.startswith("NO"):
            response = "NO: No security vulnerability.\nReason:\n" + response
        # 移除任何"YES:"开头的行
        lines = response.split('\n')
        lines = [l for l in lines if not l.strip().startswith("YES:")]
        response = '\n'.join(lines)
    
    return response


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
    diff_input = f"--- fix_before.c\n+++ fix_after.c\n{item['code_before'][:1500]}\n---\n{item['code_after'][:1500]}"
    
    # 提取reasoning部分
    vul_reason = vul_response.replace("YES: A security vulnerability detected.", "").strip()
    safe_reason = safe_response.replace("NO: No security vulnerability.", "").strip()
    
    diff_output = f"A security vulnerability detected reason:\n{vul_reason}\n\nNo security vulnerability reason:\n{safe_reason}"
    
    entries.append({
        "instruction": diff_instruction,
        "input": diff_input,
        "output": diff_output
    })
    
    return entries


def main():
    parser = argparse.ArgumentParser(description='Generate reasoning for BigVul using Qwen2.5-Coder-32B (V2)')
    parser.add_argument('--input', type=str, required=True,
                        help='Input JSONL file (e.g., bigvul_train.jsonl)')
    parser.add_argument('--output', type=str, required=True,
                        help='Output JSON file (SFT format)')
    parser.add_argument('--model_path', type=str,
                        default='/home/qianxu/PO4Vul/Model/Qwen2.5-Coder-32B-Instruct/Qwen/Qwen2___5-Coder-32B-Instruct',
                        help='Path to Qwen2.5-Coder-32B model')
    parser.add_argument('--max_tokens', type=int, default=800,
                        help='Max tokens for generation')
    parser.add_argument('--max_samples', type=int, default=None,
                        help='Max samples to process (for testing)')
    parser.add_argument('--resume_from', type=int, default=0,
                        help='Resume from sample index')
    parser.add_argument('--save_every', type=int, default=50,
                        help='Save checkpoint every N samples')
    parser.add_argument('--load_in_4bit', action='store_true',
                        help='Load model in 4-bit quantization')
    parser.add_argument('--load_in_8bit', action='store_true',
                        help='Load model in 8-bit quantization')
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
    
    print(f"Model loaded.")
    
    # 加载数据
    print(f"Loading data from {args.input}...")
    data = load_data(args.input)
    
    if args.max_samples:
        data = data[:args.max_samples]
    
    print(f"Total samples to process: {len(data)}")
    
    # 加载已有结果
    all_sft_entries = []
    start_idx = 0
    
    checkpoint_path = args.output.replace('.json', '_checkpoint.json')
    if args.resume_from > 0 and os.path.exists(checkpoint_path):
        with open(checkpoint_path, 'r', encoding='utf-8') as f:
            all_sft_entries = json.load(f)
        start_idx = args.resume_from
        print(f"Loaded {len(all_sft_entries)} existing entries, resuming from {start_idx}")
    
    # 逐样本处理
    for i in tqdm(range(start_idx, len(data)), desc="Generating reasoning"):
        item = data[i]
        
        try:
            # 获取CWE和CVE信息
            cwe_id = item.get('cwe_id', 'Unknown')
            if cwe_id == 'nan' or not cwe_id:
                cwe_id = 'Unknown'
            summary = item.get('summary', '')[:200] if item.get('summary') else ''
            
            # 生成漏洞代码分析（使用few-shot）
            vul_prompt = VUL_ANALYSIS_PROMPT.format(
                fewshot_vul_code=FEWSHOT_VUL_CODE,
                fewshot_vul_response=FEWSHOT_VUL_RESPONSE,
                cwe_id=cwe_id,
                summary=summary,
                code=item['code_before'][:3000]
            )
            vul_response = generate_response(model, tokenizer, vul_prompt, args.max_tokens)
            vul_response = fix_response_format(vul_response, is_vulnerable=True)
            
            # 生成安全代码分析（使用few-shot）
            safe_prompt = SAFE_ANALYSIS_PROMPT.format(
                fewshot_safe_code=FEWSHOT_SAFE_CODE,
                fewshot_safe_response=FEWSHOT_SAFE_RESPONSE,
                code=item['code_after'][:3000]
            )
            safe_response = generate_response(model, tokenizer, safe_prompt, args.max_tokens)
            safe_response = fix_response_format(safe_response, is_vulnerable=False)
            
            # 生成SFT entries
            entries = generate_sft_entries(item, vul_response, safe_response)
            all_sft_entries.extend(entries)
            
        except Exception as e:
            print(f"\nError at sample {i}: {e}")
            continue
        
        # 定期保存checkpoint
        if (i + 1) % args.save_every == 0:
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
