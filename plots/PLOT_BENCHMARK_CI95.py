import matplotlib.pyplot as plt
import numpy as np

# Data from terminal output (5 folds)
models = ["BCNN1D", "ResNet1D", "ConvNeXt1D", "Transformer1D", "Mamba1D"]

# Accuracy [%]
acc_data = {
    "BCNN1D": [90.51, 100.00, 100.00, 93.13, 50.62],
    "ResNet1D": [91.97, 100.00, 99.18, 91.60, 51.85],
    "ConvNeXt1D": [98.54, 100.00, 99.18, 98.47, 54.32],
    "Transformer1D": [95.62, 100.00, 99.18, 98.47, 46.91],
    "Mamba1D": [95.62, 100.00, 99.59, 100.00, 46.91]
}

# AUROC (Entropy)
auc_data = {
    "BCNN1D": [0.6440, 0.9194, 0.8494, 0.7631, 0.5626],
    "ResNet1D": [0.7390, 0.8989, 0.5400, 0.6578, 0.6878],
    "ConvNeXt1D": [0.7152, 0.9448, 0.5090, 0.6802, 0.8190],
    "Transformer1D": [0.4617, 0.8408, 0.4441, 0.4255, 0.6835],
    "Mamba1D": [0.7087, 0.8214, 0.6042, 0.7882, 0.3990]
}

def calculate_stats_ci95(data_dict, limit):
    means = []
    err_low = []
    err_high = []
    N = 5
    t_val = 2.776 # t-value for 95% CI with df=4 (N=5)
    
    for model in models:
        scores = data_dict[model]
        m = np.mean(scores)
        s = np.std(scores, ddof=1) # Sample standard deviation
        se = s / np.sqrt(N) # Standard Error
        ci = t_val * se # 95% Confidence Interval
        
        means.append(m)
        # Cap errors at physical limits [0, limit]
        err_low.append(min(ci, m))
        err_high.append(min(ci, limit - m))
        
    return means, [err_low, err_high]

acc_means, acc_ci = calculate_stats_ci95(acc_data, 100.0)
auc_means, auc_ci = calculate_stats_ci95(auc_data, 1.0)

# High-quality Plotting
plt.style.use('seaborn-v0_8-whitegrid')
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

colors = ['#2E86C1', '#28B463', '#E67E22', '#8E44AD', '#D35400']

# Plot 1: Accuracy
x = np.arange(len(models))
bars1 = ax1.bar(x, acc_means, yerr=acc_ci, align='center', alpha=0.8, ecolor='black', capsize=10, color=colors)
ax1.set_ylabel('Accuracy (%)', fontsize=14, fontweight='bold')
ax1.set_title('In-Distribution Classification (95% CI)', fontsize=15, pad=15, fontweight='bold')
ax1.set_xticks(x)
ax1.set_xticklabels(models, rotation=15, fontsize=12)
ax1.set_ylim(0, 110)

# Plot 2: AUROC
bars2 = ax2.bar(x, auc_means, yerr=auc_ci, align='center', alpha=0.8, ecolor='black', capsize=10, color=colors)
ax2.set_ylabel('AUROC (Entropy-based)', fontsize=14, fontweight='bold')
ax2.set_title('OOD Detection (95% CI)', fontsize=15, pad=15, fontweight='bold')
ax2.set_xticks(x)
ax2.set_xticklabels(models, rotation=15, fontsize=12)
ax2.set_ylim(0, 1.05)

# Add value labels
def autolabel(rects, ax, is_auc=False):
    for rect in rects:
        height = rect.get_height()
        label = f'{height:.2f}' if is_auc else f'{height:.1f}'
        ax.annotate(label,
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3), 
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=12, fontweight='bold')

autolabel(bars1, ax1)
autolabel(bars2, ax2, is_auc=True)

plt.tight_layout()
save_path = '/home/lee/bcnn/visuals/benchmark_with_ci95.png'
plt.savefig(save_path, dpi=300)
# Sync to brain
import os
os.system(f'cp {save_path} /home/lee/.gemini/antigravity/brain/306f3976-3387-4240-a0ad-3f1228a08352/benchmark_with_ci95.png')

print(f"CI95 graph saved at {save_path}")
