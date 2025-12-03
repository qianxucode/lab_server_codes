"""
COPO Step 1: 使用当前模型对验证集进行推理
记录每个样本的预测结果和CWE类别
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import argparse
import os
import json
from tqdm import tqdm
import re
import sys

sys.path.append('/home/qianxu/PO4Vul/Src/Eval')
from utils import SYS_INST, PROMPT_INST_COT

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

def truncate_tokens(messages, tokenizer, max_tokens=4096, max_gen_length=512):
    max_input_tokens = max_tokens - max_gen_length
    num_tokens = 0
    trunc_messages = []
    
    for message in messages:
        tm = {}
        for key, value in message.items():
            encoded = tokenizer.encode(value)
            num_tokens += len(encoded)
            if num_tokens > max_input_tokens:
                tm[key] = tokenizer.decode(encoded[:max_input_tokens - num_tokens])
                break
            else:
                tm[key] = value
        trunc_messages.append(tm)
    return trunc_messages

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--base_model', type=str, 
                        default="/home/qianxu/PO4Vul/Model/Llama-3.1-8B-Instruct/LLM-Research/Meta-Llama-3___1-8B-Instruct")
    parser.add_argument('--adapter_path', type=str, required=True)
    parser.add_argument('--data_path', type=str, required=True)
    parser.add_argument('--output_file', type=str, required=True)
    parser.add_argument('--round', type=int, default=0, help='COPO round number')
    args = parser.parse_args()
    
    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
    
    device = "cuda"
    
    print(f"Loading base model from {args.base_model}...")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    tokenizer.pad_token = tokenizer.eos_token
    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model, 
        torch_dtype=torch.bfloat16,
        device_map="auto"
    )
    
    print(f"Loading LoRA adapter from {args.adapter_path}...")
    model = PeftModel.from_pretrained(base_model, args.adapter_path)
    model.eval()
    
    # 读取数据
    with open(args.data_path, 'r') as f:
        samples = [json.loads(line) for line in f]
    
    print(f"Processing {len(samples)} samples...")
    
    # 跳过已处理的样本
    processed = 0
    if os.path.exists(args.output_file):
        with open(args.output_file, 'r') as f:
            processed = sum(1 for _ in f)
        print(f"Skipping {processed} already processed samples...")
        samples = samples[processed:]
    
    inst = PROMPT_INST_COT
    
    with open(args.output_file, "a") as f:
        for sample in tqdm(samples):
            # 确定CWE类别
            cwe_id = sample['cwe'][0] if sample.get('cwe') and len(sample['cwe']) > 0 else None
            if cwe_id:
                cwe_num = extract_number(cwe_id)
                category = find_category(CWE_DICT, cwe_num)
            else:
                category = 11  # 未知类别
            
            prompt = inst.format(func=sample["func"])
            
            messages = [
                {"role": "system", "content": SYS_INST},
                {"role": "user", "content": prompt}
            ]
            messages = truncate_tokens(messages, tokenizer)
            
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            model_inputs = tokenizer([text], return_tensors="pt", padding=True, truncation=True).to(device)
            
            with torch.no_grad():
                outputs = model.generate(
                    model_inputs['input_ids'],
                    attention_mask=model_inputs['attention_mask'],
                    return_dict_in_generate=True,
                    output_scores=True,
                    max_new_tokens=512,
                    pad_token_id=tokenizer.eos_token_id,
                    do_sample=False
                )
            
            decoded_output = tokenizer.decode(outputs.sequences[0], skip_special_tokens=True)
            
            # 提取response
            if "assistant" in decoded_output.lower():
                response = decoded_output.split("assistant")[-1].strip()
            else:
                response = decoded_output
            
            # 提取预测概率
            logits = outputs.scores
            probs = [torch.nn.functional.softmax(logit, dim=-1) for logit in logits]
            generated_tokens = outputs.sequences[0][len(model_inputs['input_ids'][0]):]
            
            yes_token_ids = tokenizer.encode("Yes", add_special_tokens=False) + tokenizer.encode("YES", add_special_tokens=False)
            no_token_ids = tokenizer.encode("No", add_special_tokens=False) + tokenizer.encode("NO", add_special_tokens=False)
            
            label_prob = 0.5
            for i, token in enumerate(generated_tokens):
                if token.item() in yes_token_ids or token.item() in no_token_ids:
                    label_prob = probs[i][0, token].item()
                    break
            
            result = {
                "commit_id": sample.get("commit_id", sample.get("idx")),
                "func": sample["func"],
                "target": sample["target"],
                "cwe": sample.get("cwe", []),
                "category": category,
                "response": response,
                "label_prob": label_prob
            }
            
            f.write(json.dumps(result) + '\n')
            f.flush()
    
    print(f"Inference complete! Output: {args.output_file}")

if __name__ == "__main__":
    main()
