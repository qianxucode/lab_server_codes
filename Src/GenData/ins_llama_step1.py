"""
Llama-3.1-8B Inference Script for COPO Step1
Usage: python ins_llama_step1.py --data_path ./bigvul_valid_paired.jsonl --number 0
"""
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import tiktoken
import argparse
import os
import json
from tqdm import tqdm
import re

from utils import SYS_INST, PROMPT_INST_COT

def count_tokens(text, tokenizer):
    return len(tokenizer.encode(text))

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
    return 10  # Default category

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default="saves/llama3.1_vul/full/sft", help='Model path')
    parser.add_argument('--data_path', type=str, default='./bigvul_valid_paired.jsonl', help='Data path')
    parser.add_argument('--output_folder', type=str, default='./output_type_dir', help='Output folder')
    parser.add_argument('--max_gen_length', type=int, default=2048)
    parser.add_argument('--number', type=int, default=0)
    args = parser.parse_args()
    
    os.makedirs(args.output_folder, exist_ok=True)
    output_file = os.path.join(args.output_folder, f"bigvul_{args.data_path.split('/')[-1]}_{args.number}.jsonl")
    
    device = "cuda"
    model_name = args.model
    
    print(f"Loading model from {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16).to(device)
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
    
    with open(output_file, "a") as f:
        for p in tqdm(prompts):
            # Determine CWE category
            cwe_id = p['cwe'][0] if isinstance(p['cwe'], list) else p['cwe']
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
                    pad_token_id=tokenizer.eos_token_id
                )
            
            decoded_output = tokenizer.decode(outputs.sequences[0], skip_special_tokens=True)
            
            # Extract label probability
            logits = outputs.scores
            probs = [torch.nn.functional.softmax(logit, dim=-1) for logit in logits]
            generated_tokens = outputs.sequences[0][len(model_inputs['input_ids'][0]):]
            
            yes_token_ids = tokenizer.encode("Yes", add_special_tokens=False) + tokenizer.encode("YES", add_special_tokens=False)
            no_token_ids = tokenizer.encode("No", add_special_tokens=False) + tokenizer.encode("NO", add_special_tokens=False)
            
            token_prob = 0.5
            token_str = "Unknown"
            
            for i, token in enumerate(generated_tokens):
                if token.item() in yes_token_ids or token.item() in no_token_ids:
                    token_str = tokenizer.decode(token)
                    token_prob = probs[i][0, token].item()
                    break
            
            p["label_prob"] = token_prob
            p["label_pred"] = token_str
            p["response"] = decoded_output
            
            f.write(json.dumps(p))
            f.write("\n")
            f.flush()

if __name__ == "__main__":
    main()
