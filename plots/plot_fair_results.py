import json
import matplotlib.pyplot as plt
import numpy as np

# Set style for academic publication
plt.rcParams.update({
    'font.size': 12,
    'axes.labelsize': 14,
    'axes.titlesize': 16,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'legend.fontsize': 12,
    'figure.titlesize': 18,
    'axes.grid': True,
    'grid.alpha': 0.3,
    'grid.linestyle': '--'
})

def plot_model_comparison():
    with open("results/ood_benchmark_all_results_fair.json", "r") as f:
        data = json.load(f)
    
    models = list(data.keys())
    # Shorten names for plot if needed
    labels = [m.replace("1D", "") for m in models]
    
    acc = [data[m]["Accuracy"] for m in models]
    ent_auc = [data[m]["AUROC_Entropy"] for m in models]
    eng_auc = [data[m]["AUROC_Energy"] for m in models]
    
    x = np.arange(len(labels))
    width = 0.25
    
    fig, ax1 = plt.subplots(figsize=(10, 6))
    
    # Plot Accuracy on primary Y axis
    rects1 = ax1.bar(x - width, acc, width, label='In-Dist Accuracy (%)', color='#4A90E2', alpha=0.8)
    ax1.set_ylabel('Accuracy (%)')
    ax1.set_ylim(0, 105)
    
    # Create twin axis for AUC
    ax2 = ax1.twinx()
    rects2 = ax2.bar(x, ent_auc, width, label='OOD AUROC (Entropy)', color='#F5A623', alpha=0.8)
    rects3 = ax2.bar(x + width, eng_auc, width, label='OOD AUROC (Energy)', color='#7ED321', alpha=0.8)
    ax2.set_ylabel('AUROC Score')
    ax2.set_ylim(0, 1.0)
    
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_title("Fair Benchmarking Across 5 Architectures")
    
    # Combine legends
    lines, labels_leg = ax1.get_legend_handles_labels()
    lines2, labels_leg2 = ax2.get_legend_handles_labels()
    ax1.legend(lines + lines2, labels_leg + labels_leg2, loc='lower center', bbox_to_anchor=(0.5, -0.2), ncol=3)
    
    plt.tight_layout()
    plt.savefig("fair_model_comparison.png", dpi=300, bbox_inches='tight')
    print("Saved fair_model_comparison.png")

def plot_mc_sensitivity():
    with open("results/loso_ood_mc_report_final_sync.json", "r") as f:
        data = json.load(f)
    
    mc_counts = sorted([int(k) for k in data.keys()])
    acc = [data[str(mc)]["Accuracy"] for mc in mc_counts]
    ent_auc = [data[str(mc)]["AUROC_Entropy"] for mc in mc_counts]
    eng_auc = [data[str(mc)]["AUROC_Energy"] for mc in mc_counts]
    
    fig, ax1 = plt.subplots(figsize=(10, 6))
    
    # Plot Accuracy
    lns1 = ax1.plot(mc_counts, acc, marker='o', linestyle='-', linewidth=2, color='#4A90E2', label='Accuracy (%)')
    ax1.set_xlabel('Monte Carlo Samples (MC Count)')
    ax1.set_ylabel('Accuracy (%)')
    ax1.set_ylim(min(acc)-1, max(acc)+1)
    
    # Twin axis for AUC
    ax2 = ax1.twinx()
    lns2 = ax2.plot(mc_counts, ent_auc, marker='s', linestyle='--', linewidth=2, color='#F5A623', label='AUROC (Entropy)')
    lns3 = ax2.plot(mc_counts, eng_auc, marker='^', linestyle=':', linewidth=2, color='#7ED321', label='AUROC (Energy)')
    ax2.set_ylabel('AUROC Score')
    ax2.set_ylim(0.6, 0.8) # Adjust based on data range
    
    plt.title("BCNN Stability vs. Monte Carlo Sampling Count")
    
    # Combine legends
    lns = lns1 + lns2 + lns3
    labs = [l.get_label() for l in lns]
    ax1.legend(lns, labs, loc='lower right')
    
    plt.tight_layout()
    plt.savefig("bcnn_mc_stability.png", dpi=300)
    print("Saved bcnn_mc_stability.png")

if __name__ == "__main__":
    plot_model_comparison()
    plot_mc_sensitivity()
