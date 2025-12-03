"""
Generate DPO data for BigVul dataset
Based on task_c0.py but adapted for BigVul
Usage: python task_bigvul_dpo.py --number 0
"""
import jsonlines
import json
from tqdm import tqdm
import os
import re
import tiktoken
import random
import argparse

def count_tokens(text):
    encoder = tiktoken.get_encoding("cl100k_base")
    tokens = encoder.encode(text)
    return len(tokens)

def extract_number(cwe_string):
    if cwe_string is None:
        return None
    match = re.search(r'\d+', str(cwe_string))
    return int(match.group()) if match else None

def find_key(cwe_dict, value):
    for key, values in cwe_dict.items():
        if str(value) in values:
            return key
    return 10

# CWE categories
cwe_dict = {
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

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--number", type=int, default=0, help="Iteration number")
    parser.add_argument("--input_file", type=str, default="/home/qianxu/PO4Vul/Data/BigVul_Split/train_paired.jsonl")
    parser.add_argument("--category_file", type=str, default="./output_type_dir/bigvul_dpo_v0.jsonl")
    parser.add_argument("--output_dir", type=str, default="/home/qianxu/PO4Vul/Data/BigVul_SFT")
    args = parser.parse_args()
    
    # Load paired data
    print("Loading paired data...")
    querys = []
    with jsonlines.open(args.input_file) as reader:
        for obj in reader:
            querys.append(obj)
    print(f"Loaded {len(querys)} paired samples")
    
    # Load category accuracy (if exists)
    if os.path.exists(args.category_file):
        with open(args.category_file, 'r') as f:
            categories = json.loads(f.readline())
        print(f"Loaded category accuracy: {categories}")
    else:
        # Default: sample all equally
        categories = {str(i): 0.5 for i in range(11)}
        print("No category file found, using default sampling")
    
    results = []
    
    for pos in tqdm(range(len(querys))):
        query = querys[pos]
        
        # Get CWE category
        cwe_id = query.get('cwe_id', [None])
        if isinstance(cwe_id, list):
            cwe_id = cwe_id[0] if cwe_id else None
        
        if cwe_id is not None:
            cwe = extract_number(cwe_id)
            category = find_key(cwe_dict, cwe)
        else:
            category = 10
        
        # Sampling based on category accuracy (lower accuracy = higher sampling probability)
        probabilities = {cat: 1 - float(acc) for cat, acc in categories.items()}
        random_number = random.random()
        if random_number >= probabilities.get(str(category), 0.5):
            continue
        
        code_before = query['code_before']
        code_after = query['code_after']
        
        # Token length check
        token_length = 2048
        if count_tokens(code_before) >= token_length or count_tokens(code_after) >= token_length:
            continue
        
        # Get reasoning (if available)
        code_before_reason = query.get('answer_before', 'Vulnerability detected in the code.')
        code_after_reason = query.get('answer_after', 'The vulnerability has been fixed.')
        
        code_before_target = "YES: A security vulnerability detected."
        code_after_target = "NO: No security vulnerability."
        
        instruction = """You are a security expert that is good at static program analysis. Please analyze the following code and indicate your analysis result with one of the options: 
(1) YES: A security vulnerability detected.
(2) NO: No security vulnerability."""
        
        # Clean reasoning
        code_before_reason = code_before_reason.replace("code before the fix", "code").replace("Code Before", "Code").replace("code before", "code")
        code_after_reason = code_after_reason.replace("code after the fix", "code").replace("Code After", "Code").replace("code After", "code")
        
        # DPO pair 1: Fixed code (correct: NO, rejected: YES)
        result = {
            "conversations": [
                {"from": "human", "value": instruction + '\n' + code_after}
            ],
            "chosen": {"from": "gpt", "value": code_after_target + '\n' + 'Reason:\n' + code_after_reason},
            "rejected": {"from": "gpt", "value": code_before_target + '\n' + 'Reason:\n' + code_before_reason}
        }
        results.append(result)
        
        # DPO pair 2: Vulnerable code (correct: YES, rejected: NO)
        result = {
            "conversations": [
                {"from": "human", "value": instruction + '\n' + code_before}
            ],
            "chosen": {"from": "gpt", "value": code_before_target + '\n' + 'Reason:\n' + code_before_reason},
            "rejected": {"from": "gpt", "value": code_after_target + '\n' + 'Reason:\n' + code_after_reason}
        }
        results.append(result)
    
    # Save results
    output_file = os.path.join(args.output_dir, f"bigvul_train_dpo_v{args.number}.json")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=4)
    
    print(f"Generated {len(results)} DPO pairs, saved to {output_file}")
