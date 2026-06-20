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

def plot_dropout_ablation():
    with open("bcnn_dropout_ablation_results.json", "r") as f:
        data = json.load(f)
    
    # Sort rates numerically
    rates = sorted([float(k) for k in data.keys()])
    acc = [data[f"{r:.1f}" if f"{r:.1f}" in data else str(r)]["Accuracy"] for r in rates]
    ent_auc = [data[f"{r:.1f}" if f"{r:.1f}" in data else str(r)]["AUROC_Entropy"] for r in rates]
    eng_auc = [data[f"{r:.1f}" if f"{r:.1f}" in data else str(r)]["AUROC_Energy"] for r in rates]
    
    fig, ax1 = plt.subplots(figsize=(10, 6))
    
    # Plot Accuracy (Primary Y)
    lns1 = ax1.plot(rates, acc, marker='o', linestyle='-', linewidth=2.5, color='#4A90E2', label='In-Dist Accuracy (%)')
    ax1.set_xlabel('Dropout Rate')
    ax1.set_ylabel('Accuracy (%)')
    ax1.set_ylim(min(acc)-2, max(acc)+2)
    
    # Twin axis for AUC (Secondary Y)
    ax2 = ax1.twinx()
    lns2 = ax2.plot(rates, ent_auc, marker='s', linestyle='--', linewidth=2.5, color='#F5A623', label='OOD AUROC (Entropy)')
    lns3 = ax2.plot(rates, eng_auc, marker='^', linestyle=':', linewidth=2.5, color='#7ED321', label='OOD AUROC (Energy)')
    ax2.set_ylabel('AUROC Score')
    ax2.set_ylim(min(min(ent_auc), min(eng_auc))-0.05, max(max(ent_auc), max(eng_auc))+0.05)
    
    plt.title("BCNN Sensitivity to Dropout Rate (MC=100)")
    
    # Combine legends
    lns = lns1 + lns2 + lns3
    labs = [l.get_label() for l in lns]
    ax1.legend(lns, labs, loc='lower left')
    
    plt.tight_layout()
    plt.savefig("bcnn_dropout_ablation.png", dpi=300)
    print("Saved bcnn_dropout_ablation.png")

if __name__ == "__main__":
    plot_dropout_ablation()
