"""
Prepare BigVul evaluation data in the format required by Eval scripts
Converts BigVul split data to the format expected by ins_llama_step1.py
"""
import json
import argparse
from tqdm import tqdm

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=str, required=True, help='Input JSONL file (e.g., valid_paired.jsonl)')
    parser.add_argument('--output', type=str, required=True, help='Output JSONL file')
    args = parser.parse_args()
    
    results = []
    
    with open(args.input, 'r') as f:
        for line in tqdm(f, desc="Processing"):
            data = json.loads(line)
            
            # Vulnerable code sample
            vul_sample = {
                "project": data.get("project", "bigvul"),
                "commit_id": data.get("commit_id", str(data.get("idx", "unknown"))),
                "func": data["code_before"],
                "target": 1,  # Vulnerable
                "cwe": data.get("cwe_id", [None])
            }
            results.append(vul_sample)
            
            # Fixed code sample
            fix_sample = {
                "project": data.get("project", "bigvul"),
                "commit_id": data.get("commit_id", str(data.get("idx", "unknown"))),
                "func": data["code_after"],
                "target": 0,  # Safe
                "cwe": data.get("cwe_id", [None])
            }
            results.append(fix_sample)
    
    with open(args.output, 'w') as f:
        for r in results:
            f.write(json.dumps(r) + '\n')
    
    print(f"Generated {len(results)} samples ({len(results)//2} pairs)")
    print(f"Saved to {args.output}")

if __name__ == "__main__":
    main()
