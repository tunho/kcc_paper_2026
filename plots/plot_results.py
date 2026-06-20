import json
import matplotlib.pyplot as plt
import numpy as np

# Load the data
with open('results/ood_benchmark_all_results_fair.json', 'r') as f:
    data = json.load(f)

models = list(data.keys())
accuracies = [data[m]['Validation Accuracy'] for m in models]
ood_entropy = [data[m]['OOD_Entropy'] for m in models]
id_entropy = [data[m]['ID_Entropy'] for m in models]
safety_gap = [data[m]['Safety Gap'] for m in models]

# Professional Plotting Style
plt.style.use('seaborn-v0_8-whitegrid')
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

# 1. Accuracy vs Warning Power (Safety) Scatter Plot
colors = ['#3498db', '#e74c3c', '#9b59b6', '#f1c40f', '#2ecc71']
for i, model in enumerate(models):
    ax1.scatter(accuracies[i], ood_entropy[i], s=300, color=colors[i], edgecolors='black', label=model, alpha=0.8)
    ax1.text(accuracies[i]+0.2, ood_entropy[i], model.split(' (')[0], fontsize=12, fontweight='bold')

ax1.set_xlabel('Classification Accuracy (%)', fontsize=14, fontweight='bold')
ax1.set_ylabel('Unknown Detection Power (Entropy)', fontsize=14, fontweight='bold')
ax1.set_title('Reliability-Safety Mapping', fontsize=16, fontweight='bold', pad=20)
ax1.set_xlim(min(accuracies)-2, 100)
ax1.set_ylim(min(ood_entropy)-0.05, max(ood_entropy)+0.05)

# Add Safe Zone / Danger Zone highlight
ax1.axhspan(0.38, 0.5, color='green', alpha=0.1)
ax1.text(87, 0.42, 'SAFE ZONE', color='green', fontweight='bold', fontsize=12)
ax1.axhspan(0.3, 0.35, color='red', alpha=0.1)
ax1.text(87, 0.32, 'DANGER ZONE (Overconfident)', color='red', fontweight='bold', fontsize=12)

# 2. Entropy Margin (ID vs OOD)
x = np.arange(len(models))
width = 0.35

ax2.bar(x - width/2, id_entropy, width, label='In-Dist (Known)', color='#bdc3c7', alpha=0.7)
ax2.bar(x + width/2, ood_entropy, width, label='OOD (Unknown)', color='#e67e22', alpha=0.9)

ax2.set_ylabel('Uncertainty Level (Entropy)', fontsize=14, fontweight='bold')
ax2.set_title('Evidence of Safety Margin', fontsize=16, fontweight='bold', pad=20)
ax2.set_xticks(x)
ax2.set_xticklabels([m.split(' (')[0] for m in models], rotation=15, fontsize=11)
ax2.legend()

plt.tight_layout()
plt.savefig('bcnn_safety_benchmark.png', dpi=300)
print("Graph saved as bcnn_safety_benchmark.png")
