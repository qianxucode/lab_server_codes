"""
COPO Step 2: 计算每个CWE类别的准确率
输出类别准确率到文件，用于Step3的加权采样
"""
import json
import argparse
from collections import defaultdict
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score
import os

def process_detect_vul(value):
    """从response中提取YES/NO判断"""
    if "NO:" in value:
        return 0
    elif "YES:" in value:
        return 1
    elif "vulnerability in target code" in value:
        return 1   
    elif "vulnerability in the target code" in value:
        return 1 
    elif "YES" in value:
        return 1    
    elif "NO" in value:
        return 0   
    else:
        return 0

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_file", type=str, required=True, help="Step1推理结果文件")
    parser.add_argument("--output_dir", type=str, required=True, help="输出目录")
    parser.add_argument("--round", type=int, default=0, help="COPO轮次")
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 读取推理结果
    with open(args.input_file, 'r') as f:
        data = [json.loads(line) for line in f]
    
    # 按类别分组
    category_data = defaultdict(lambda: {'ground_truth': [], 'pred': [], 'prob': []})
    
    all_gt = []
    all_pred = []
    
    for item in data:
        gt = item['target']
        pred = process_detect_vul(item['response'])
        category = item['category']
        prob = item.get('label_prob', 0.5)
        
        category_data[category]['ground_truth'].append(gt)
        category_data[category]['pred'].append(pred)
        category_data[category]['prob'].append(prob)
        
        all_gt.append(gt)
        all_pred.append(pred)
    
    # 计算整体指标
    overall_acc = accuracy_score(all_gt, all_pred)
    overall_f1 = f1_score(all_gt, all_pred)
    overall_bal_acc = balanced_accuracy_score(all_gt, all_pred)
    
    print("=" * 60)
    print(f"COPO Round {args.round} - 验证集评估结果")
    print("=" * 60)
    print(f"Overall Accuracy: {overall_acc*100:.2f}%")
    print(f"Overall Balanced Accuracy: {overall_bal_acc*100:.2f}%")
    print(f"Overall F1: {overall_f1*100:.2f}%")
    print()
    
    # 计算每个类别的准确率
    category_accuracy = {}
    print("Category-wise Accuracy:")
    print("-" * 40)
    
    for cat in sorted(category_data.keys()):
        values = category_data[cat]
        if len(values['ground_truth']) > 0:
            acc = accuracy_score(values['ground_truth'], values['pred'])
            category_accuracy[cat] = round(acc, 4)
            print(f"  Category {cat}: {acc*100:.2f}% ({len(values['ground_truth'])} samples)")
    
    # 保存类别准确率到文件
    output_file = os.path.join(args.output_dir, f"category_acc_v{args.round}.json")
    with open(output_file, 'w') as f:
        json.dump(category_accuracy, f, indent=2)
    
    print()
    print(f"类别准确率已保存到: {output_file}")
    
    # 保存详细结果
    results_file = os.path.join(args.output_dir, f"eval_results_v{args.round}.json")
    results = {
        "round": args.round,
        "overall_accuracy": round(overall_acc, 4),
        "overall_balanced_accuracy": round(overall_bal_acc, 4),
        "overall_f1": round(overall_f1, 4),
        "category_accuracy": category_accuracy,
        "total_samples": len(data)
    }
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"详细结果已保存到: {results_file}")

if __name__ == "__main__":
    main()
