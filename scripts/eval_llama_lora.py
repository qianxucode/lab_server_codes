"""
Llama-3.1-8B LoRA Evaluation Script
用于评估LoRA微调后的Llama模型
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

def truncate_tokens_from_messages(messages, tokenizer, max_tokens=4096, max_gen_length=2048):
    """Truncate messages if they exceed token limit."""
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

def construct_prompts(input_file, inst):
    with open(input_file, "r") as f:
        samples = f.readlines()
    samples = [json.loads(sample) for sample in samples]
    prompts = []
    for sample in samples:
        commit_id = sample.get("commit_id", sample.get("idx", "unknown"))
        p = {"commit_id": commit_id}
        p["func"] = sample["func"]
        p["target"] = sample["target"]
        p["prompt"] = inst.format(func=sample["func"])
        p["cwe"] = sample.get("cwe", [None])
        prompts.append(p)
    return prompts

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

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--base_model', type=str, 
                        default="/home/qianxu/PO4Vul/Model/Llama-3.1-8B-Instruct/LLM-Research/Meta-Llama-3___1-8B-Instruct",
                        help='Base model path')
    parser.add_argument('--adapter_path', type=str, required=True, help='LoRA adapter path')
    parser.add_argument('--data_path', type=str, required=True, help='Test data path')
    parser.add_argument('--output_file', type=str, required=True, help='Output file path')
    parser.add_argument('--max_gen_length', type=int, default=512)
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
    
    inst = PROMPT_INST_COT
    prompts = construct_prompts(args.data_path, inst)
    
    print(f"Processing {len(prompts)} samples...")
    
    # 跳过已处理的样本
    processed = 0
    if os.path.exists(args.output_file):
        with open(args.output_file, 'r') as f:
            processed = sum(1 for _ in f)
        print(f"Skipping {processed} already processed samples...")
        prompts = prompts[processed:]
    
    with open(args.output_file, "a") as f:
        for p in tqdm(prompts):
            # Determine CWE category
            cwe_id = p['cwe'][0] if isinstance(p['cwe'], list) and len(p['cwe']) > 0 else p['cwe']
            if cwe_id is not None:
                cwe = extract_number(cwe_id)
                category = find_key(cwe_dict, cwe)
                p["category"] = category
            else:
                p["category"] = 11
            
            messages = [
                {"role": "system", "content": SYS_INST},
                {"role": "user", "content": p["prompt"]}
            ]
            messages = truncate_tokens_from_messages(messages, tokenizer, max_gen_length=args.max_gen_length)
            
            # Apply chat template
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            model_inputs = tokenizer([text], return_tensors="pt", padding=True, truncation=True).to(device)
            
            with torch.no_grad():
                outputs = model.generate(
                    model_inputs['input_ids'],
                    attention_mask=model_inputs['attention_mask'],
                    return_dict_in_generate=True,
                    output_scores=True,
                    max_new_tokens=args.max_gen_length,
                    pad_token_id=tokenizer.eos_token_id,
                    do_sample=False
                )
            
            decoded_output = tokenizer.decode(outputs.sequences[0], skip_special_tokens=True)
            
            # Extract response (after assistant header)
            if "assistant" in decoded_output.lower():
                response = decoded_output.split("assistant")[-1].strip()
            else:
                response = decoded_output
            
            # Extract label from response
            response_lower = response.lower()
            if "yes" in response_lower[:50]:
                label_pred = "Yes"
            elif "no" in response_lower[:50]:
                label_pred = "No"
            else:
                label_pred = "Unknown"
            
            p["label_pred"] = label_pred
            p["response"] = response
            
            f.write(json.dumps(p))
            f.write("\n")
            f.flush()
    
    print(f"Inference complete! Output saved to {args.output_file}")

if __name__ == "__main__":
    main()
