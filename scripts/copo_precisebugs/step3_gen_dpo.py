"""
COPO Step 3: 根据准确率生成DPO数据 (PreciseBugs版本)
使用SFT数据中的GPT-4生成的reasoning
由于没有paired数据，使用漏洞/非漏洞样本配对
"""
import json
import argparse
import random
import os
import tiktoken

def normalize_code(code):
    """标准化代码用于匹配"""
    return code.strip().replace('\r\n', '\n').replace('\r', '\n')

def count_tokens(text):
    encoder = tiktoken.get_encoding("cl100k_base")
    return len(encoder.encode(text))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sft_data", type=str, required=True, help="PreciseBugs SFT训练数据")
    parser.add_argument("--category_acc_file", type=str, required=True, help="类别准确率文件")
    parser.add_argument("--output_file", type=str, required=True, help="输出DPO数据文件")
    parser.add_argument("--round", type=int, default=1, help="COPO轮次")
    parser.add_argument("--token_limit", type=int, default=2048, help="token长度限制")
    parser.add_argument("--max_samples", type=int, default=5000, help="最大DPO样本数")
    args = parser.parse_args()
    
    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
    
    # 读取类别准确率（用于采样权重）
    with open(args.category_acc_file, 'r') as f:
        category_accuracy = json.load(f)
    
    # 计算整体采样概率
    avg_acc = sum(category_accuracy.values()) / len(category_accuracy)
    sample_prob = 1 - avg_acc  # 准确率越低，采样概率越高
    print(f"整体准确率: {avg_acc:.4f}, 采样概率: {sample_prob:.4f}")
    
    # 读取SFT数据
    with open(args.sft_data, 'r') as f:
        sft_data = json.load(f)
    
    print(f"SFT数据总量: {len(sft_data)}")
    
    # 分离漏洞样本和非漏洞样本
    vul_samples = []
    safe_samples = []
    
    for item in sft_data:
        code = item['input']
        output = item['output']
        
        # 跳过过长的样本
        if count_tokens(code) >= args.token_limit:
            continue
        
        if output.startswith('YES'):
            vul_samples.append({
                'code': code,
                'output': output
            })
        elif output.startswith('NO'):
            safe_samples.append({
                'code': code,
                'output': output
            })
    
    print(f"有效漏洞样本: {len(vul_samples)}")
    print(f"有效非漏洞样本: {len(safe_samples)}")
    
    instruction = """You are a security expert that is good at static program analysis. Please analyze the following code and indicate your analysis result with one of the options: 
(1) YES: A security vulnerability detected.
(2) NO: No security vulnerability."""
    
    results = []
    random.seed(42 + args.round)
    
    # 为漏洞样本生成DPO对
    random.shuffle(vul_samples)
    random.shuffle(safe_samples)
    
    n_pairs = min(len(vul_samples), len(safe_samples), args.max_samples // 2)
    
    for i in range(n_pairs):
        # 根据采样概率决定是否采样
        if random.random() >= sample_prob * 2:  # 调整采样率
            continue
        
        vul = vul_samples[i]
        safe = safe_samples[i % len(safe_samples)]
        
        # 为漏洞代码生成DPO对 (chosen=YES, rejected=NO)
        result1 = {
            "conversations": [
                {
                    "from": "human",
                    "value": instruction + '\n' + vul['code']
                }
            ],
            "chosen": {
                "from": "gpt",
                "value": vul['output']  # YES + reasoning
            },
            "rejected": {
                "from": "gpt",
                "value": safe['output']  # NO + reasoning (来自另一个样本)
            }
        }
        results.append(result1)
        
        # 为非漏洞代码生成DPO对 (chosen=NO, rejected=YES)
        result2 = {
            "conversations": [
                {
                    "from": "human",
                    "value": instruction + '\n' + safe['code']
                }
            ],
            "chosen": {
                "from": "gpt",
                "value": safe['output']  # NO + reasoning
            },
            "rejected": {
                "from": "gpt",
                "value": vul['output']  # YES + reasoning (来自另一个样本)
            }
        }
        results.append(result2)
    
    # 保存DPO数据
    with open(args.output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    print(f"\n生成DPO样本: {len(results)}")
    print(f"DPO数据已保存到: {args.output_file}")

if __name__ == "__main__":
    main()
