"""
创建平衡的PreciseBugs SFT数据
从已生成的中间文件中提取平衡的数据集
"""
import json
import random

random.seed(42)

# 读取漏洞样本
print("读取漏洞样本...")
vul_samples = []
with open('/home/qianxu/PO4Vul/Data/PreciseBugs_SFT/vul_gpu4.json') as f:
    vul_samples.extend(json.load(f))
with open('/home/qianxu/PO4Vul/Data/PreciseBugs_SFT/vul_gpu6.json') as f:
    vul_samples.extend(json.load(f))
print(f"  漏洞SFT样本: {len(vul_samples)}")

# 读取安全样本
print("读取安全样本...")
safe_samples = []
with open('/home/qianxu/PO4Vul/Data/PreciseBugs_SFT/safe_gpu7.json') as f:
    safe_samples.extend(json.load(f))
with open('/home/qianxu/PO4Vul/Data/PreciseBugs_SFT/safe_gpu8.json') as f:
    safe_samples.extend(json.load(f))
print(f"  安全SFT样本: {len(safe_samples)}")

# 创建平衡数据集
# 策略: 取全部漏洞样本，随机抽取相同数量的安全样本
n_vul = len(vul_samples)
n_safe_to_sample = n_vul  # 1:1 平衡

print(f"\n创建平衡数据集...")
print(f"  漏洞样本: {n_vul}")
print(f"  安全样本(抽样): {n_safe_to_sample}")

# 随机抽取安全样本
safe_sampled = random.sample(safe_samples, min(n_safe_to_sample, len(safe_samples)))

# 合并
balanced_data = vul_samples + safe_sampled
random.shuffle(balanced_data)

print(f"  总样本: {len(balanced_data)}")

# 保存
output_file = '/home/qianxu/PO4Vul/Data/PreciseBugs_SFT/precisebugs_train_sft.json'
with open(output_file, 'w', encoding='utf-8') as f:
    json.dump(balanced_data, f, ensure_ascii=False, indent=2)

print(f"\n已保存平衡数据集: {output_file}")

# 验证
print("\n验证数据分布...")
vul_count = 0
safe_count = 0
for item in balanced_data:
    output = item.get('output', '')
    if 'YES' in output or 'vulnerability' in output.lower():
        vul_count += 1
    else:
        safe_count += 1

print(f"  漏洞相关: ~{vul_count}")
print(f"  安全相关: ~{safe_count}")
print(f"  比例: {vul_count/(vul_count+safe_count)*100:.1f}% : {safe_count/(vul_count+safe_count)*100:.1f}%")
