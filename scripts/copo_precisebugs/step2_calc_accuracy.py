"""
COPO Step 2: 计算类别准确率 (PreciseBugs版本)
由于PreciseBugs没有CWE信息，使用data_name作为类别
"""
import json
import argparse
import os
import re
from collections import defaultdict

def process_detect_vul(output):
    """从模型输出中提取YES/NO判断"""
    output_lower = output.lower().strip()
    if output_lower.startswith("yes"):
        return 1
    elif output_lower.startswith("no"):
        return 0
    else:
        # 尝试在文本中查找
        if "yes" in output_lower[:50]:
            return 1
        elif "no" in output_lower[:50]:
            return 0
        return -1  # 无法判断

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_file", type=str, required=True, help="推理结果文件")
    parser.add_argument("--output_dir", type=str, required=True, help="输出目录")
    parser.add_argument("--round", type=int, default=1, help="COPO轮次")
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 读取推理结果
    results = []
    with open(args.input_file, 'r') as f:
        for line in f:
            results.append(json.loads(line))
    
    print(f"读取 {len(results)} 条推理结果")
    
    # 按data_name分组计算准确率
    category_correct = defaultdict(int)
    category_total = defaultdict(int)
    
    total_correct = 0
    total_samples = 0
    
    for item in results:
        pred = process_detect_vul(item.get('output', ''))
        target = item.get('target', -1)
        data_name = item.get('data_name', 'unknown')
        
        if pred == -1:
            continue
        
        # 使用简化的类别（取data_name的前缀作为类别）
        # 或者如果没有data_name，使用target作为类别
        if data_name:
            category = data_name.split('_')[0] if '_' in data_name else data_name[:10]
        else:
            category = str(target)
        
        category_total[category] += 1
        total_samples += 1
        
        if pred == target:
            category_correct[category] += 1
            total_correct += 1
    
    # 计算类别准确率
    category_accuracy = {}
    for cat in category_total:
        if category_total[cat] > 0:
            category_accuracy[cat] = category_correct[cat] / category_total[cat]
    
    # 如果类别太少，使用整体准确率
    if len(category_accuracy) < 3:
        overall_acc = total_correct / total_samples if total_samples > 0 else 0.5
        # 创建伪类别（按target分）
        category_accuracy = {
            "0": overall_acc,  # 非漏洞
            "1": overall_acc,  # 漏洞
        }
    
    print(f"\n类别准确率:")
    for cat, acc in sorted(category_accuracy.items(), key=lambda x: x[1]):
        print(f"  {cat}: {acc:.4f}")
    
    overall_acc = total_correct / total_samples if total_samples > 0 else 0
    print(f"\n整体准确率: {overall_acc:.4f} ({total_correct}/{total_samples})")
    
    # 保存类别准确率
    output_file = os.path.join(args.output_dir, f"category_acc_v{args.round}.json")
    with open(output_file, 'w') as f:
        json.dump(category_accuracy, f, indent=2)
    
    print(f"\n类别准确率已保存到: {output_file}")

if __name__ == "__main__":
    main()
