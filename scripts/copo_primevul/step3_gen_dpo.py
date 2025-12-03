"""
COPO Step 3: 根据CWE类别准确率生成DPO数据 (PrimeVul版本)
准确率低的类别采样概率更高
使用SFT数据中的GPT-4生成的reasoning
"""
import json
import argparse
import random
import os
import re
import tiktoken

# CWE类别字典
CWE_DICT = {
    0: ['119', '125', '787', '120', '122', '131', '121'],
    1: ['20', '129', '241'],
    2: ['401', '772', '404', '399'],
    3: ['416', '415', '763', '672'],
    4: ['190', '189'],
    5: ['476'],
    6: ['287', '307', '294', '288', '290', '254'],
    7: ['400', '834', '674', '770'],
    8: ['362', '667', '361'],
    9: ['909', '665', '824', '908', '457'],
    10: ['200', '703', '369', '284', '835', '617', '22', '79', '269', '704', '89', '78', '754', '59', '327', '94', '732', '552', '276', '295', '61', '134', '682', '697', '77', '863', '707', '532', '193', '755', '345', '74', '862', '601', '252', '843', '88', '502', '281', '347', '285', '611', '346', '191', '273', '349', '311', '352', '668', '203', '918', '639', '693', '1021', '93', '681', '116', '354', '172', '522', '664', '212', '823', '113', '798', '326', '670', '331', '426', '444', '613', '209', '264', '310', '19', '17', '388', '320', '16', '417', '255']
}

def normalize_code(code):
    """标准化代码用于匹配"""
    return code.strip().replace('\r\n', '\n').replace('\r', '\n')

def count_tokens(text):
    encoder = tiktoken.get_encoding("cl100k_base")
    return len(encoder.encode(text))

def extract_number(cwe_string):
    if cwe_string is None:
        return None
    match = re.search(r'\d+', str(cwe_string))
    return int(match.group()) if match else None

def find_category(cwe_dict, value):
    for key, values in cwe_dict.items():
        if str(value) in values:
            return key
    return 10

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sft_data", type=str, required=True, help="PrimeVul SFT训练数据")
    parser.add_argument("--category_acc_file", type=str, required=True, help="类别准确率文件")
    parser.add_argument("--output_file", type=str, required=True, help="输出DPO数据文件")
    parser.add_argument("--prev_dpo_file", type=str, default=None, help="上一轮DPO数据(用于累积)")
    parser.add_argument("--round", type=int, default=1, help="COPO轮次")
    parser.add_argument("--token_limit", type=int, default=2048, help="token长度限制")
    args = parser.parse_args()
    
    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
    
    # 读取类别准确率
    with open(args.category_acc_file, 'r') as f:
        category_accuracy = json.load(f)
    
    # 计算采样概率 (1 - accuracy)
    probabilities = {str(cat): 1 - acc for cat, acc in category_accuracy.items()}
    print("采样概率 (1 - accuracy):")
    for cat, prob in sorted(probabilities.items(), key=lambda x: float(x[1]), reverse=True):
        print(f"  Category {cat}: {prob:.4f}")
    
    # 读取SFT数据并建立代码到reasoning的映射
    with open(args.sft_data, 'r') as f:
        sft_data = json.load(f)
    
    print(f"\nSFT数据总量: {len(sft_data)}")
    
    # 建立代码哈希到reasoning的映射（用于快速查找）
    code_to_reasoning = {}
    for item in sft_data:
        code = normalize_code(item['input'])
        output = item['output']
        # 使用代码的前500字符作为key（避免过长）
        code_key = code[:500]
        code_to_reasoning[code_key] = output
    
    print(f"建立代码-reasoning映射: {len(code_to_reasoning)} 条")
    
    # 如果有上一轮DPO数据，先加载
    results = []
    if args.prev_dpo_file and os.path.exists(args.prev_dpo_file):
        with open(args.prev_dpo_file, 'r') as f:
            results = json.load(f)
        print(f"加载上一轮DPO数据: {len(results)} 条")
    
    # 读取原始PrimeVul训练数据来获取配对
    # PrimeVul的paired数据是相邻的两个样本组成一对（同一个commit_id，一个target=1漏洞，一个target=0修复）
    train_paired_file = "/home/qianxu/PO4Vul/Data/PrimeVul/primevul_train_paired.jsonl"
    all_samples = []
    with open(train_paired_file, 'r') as f:
        for line in f:
            all_samples.append(json.loads(line))
    
    # 按commit_id分组，构建配对
    paired_data = []
    for i in range(0, len(all_samples), 2):
        if i + 1 < len(all_samples):
            s1, s2 = all_samples[i], all_samples[i+1]
            if s1['commit_id'] == s2['commit_id']:
                # 确定哪个是漏洞代码，哪个是修复代码
                if s1['target'] == 1:
                    paired_data.append({
                        'code_before': s1['func'],
                        'code_after': s2['func'],
                        'cwe_id': s1.get('cwe', [None])[0] if s1.get('cwe') else None,
                        'commit_id': s1['commit_id']
                    })
                else:
                    paired_data.append({
                        'code_before': s2['func'],
                        'code_after': s1['func'],
                        'cwe_id': s2.get('cwe', [None])[0] if s2.get('cwe') else None,
                        'commit_id': s2['commit_id']
                    })
    
    print(f"原始配对数据: {len(paired_data)} 对")
    
    new_samples = 0
    skipped = 0
    matched_reasoning = 0
    
    instruction = """You are a security expert that is good at static program analysis. Please analyze the following code and indicate your analysis result with one of the options: 
(1) YES: A security vulnerability detected.
(2) NO: No security vulnerability."""
    
    for pair in paired_data:
        cwe_id = pair.get('cwe_id')
        if cwe_id:
            if isinstance(cwe_id, list):
                cwe_id = cwe_id[0] if cwe_id else None
            cwe_num = extract_number(cwe_id)
            category = find_category(CWE_DICT, cwe_num)
        else:
            category = 10
        
        # 根据类别准确率决定是否采样
        cat_str = str(category)
        if cat_str not in probabilities:
            cat_str = '10'
        
        sample_prob = probabilities.get(cat_str, 0.5)
        
        if random.random() >= sample_prob:
            skipped += 1
            continue
        
        code_before = pair['code_before']
        code_after = pair['code_after']
        
        # 检查token长度
        if count_tokens(code_before) >= args.token_limit or count_tokens(code_after) >= args.token_limit:
            skipped += 1
            continue
        
        # 从SFT数据中查找对应的reasoning
        code_before_key = normalize_code(code_before)[:500]
        code_after_key = normalize_code(code_after)[:500]
        
        # 查找漏洞代码的reasoning
        if code_before_key in code_to_reasoning:
            code_before_output = code_to_reasoning[code_before_key]
            matched_reasoning += 1
        else:
            # 使用默认模板
            code_before_output = f"YES: A security vulnerability detected.\nReason:\nThe code contains a security vulnerability related to {cwe_id if cwe_id else 'unknown issue'}. The vulnerable code pattern may lead to security issues."
        
        # 查找修复代码的reasoning
        if code_after_key in code_to_reasoning:
            code_after_output = code_to_reasoning[code_after_key]
            matched_reasoning += 1
        else:
            # 使用默认模板
            code_after_output = "NO: No security vulnerability.\nReason:\nThe code has been properly fixed and no longer contains the vulnerability. The security issue has been addressed."
        
        # 为修复代码生成DPO对 (chosen=NO, rejected=YES)
        result1 = {
            "conversations": [
                {
                    "from": "human",
                    "value": instruction + '\n' + code_after
                }
            ],
            "chosen": {
                "from": "gpt",
                "value": code_after_output
            },
            "rejected": {
                "from": "gpt",
                "value": code_before_output
            }
        }
        results.append(result1)
        
        # 为漏洞代码生成DPO对 (chosen=YES, rejected=NO)
        result2 = {
            "conversations": [
                {
                    "from": "human",
                    "value": instruction + '\n' + code_before
                }
            ],
            "chosen": {
                "from": "gpt",
                "value": code_before_output
            },
            "rejected": {
                "from": "gpt",
                "value": code_after_output
            }
        }
        results.append(result2)
        
        new_samples += 2
    
    # 保存DPO数据
    with open(args.output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    print(f"\n新增DPO样本: {new_samples}")
    print(f"匹配到SFT reasoning: {matched_reasoning}")
    print(f"跳过样本: {skipped}")
    print(f"总DPO样本: {len(results)}")
    print(f"DPO数据已保存到: {args.output_file}")

if __name__ == "__main__":
    main()
