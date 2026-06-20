import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json
import os
from sklearn.metrics import confusion_matrix

def main():
    if not os.path.exists("results/real_tradeoff_cache.json"):
        print("❌ Cache not found. Please run the full PLOT_REAL_TRADE_OFF.py first.")
        return

    with open("results/real_tradeoff_cache.json", "r") as f:
        model_predictions = json.load(f)
    print("✅ Loaded data from cache.")

    thresholds = np.linspace(0.005, 0.02, 150)
    plt.figure(figsize=(9, 5.5))
    sns.set_theme(style="whitegrid")
    
    colors = {"BCNN1D": "#4A90E2", "ConvNeXt1D": "#F5A623"}
    line_styles = {"Rejection": "-", "Retention": "-."}

    for name in ["BCNN1D", "ConvNeXt1D"]:
        ents = np.array(model_predictions[name]["ents"])
        true = np.array(model_predictions[name]["true"])
        
        rej_rates, ret_rates = [], []
        for th in thresholds:
            p = (ents > th).astype(int)
            cm = confusion_matrix(true, p, labels=[0, 1])
            id_retention = cm[0,0] / (cm[0].sum() + 1e-9) * 100
            ood_rejection = cm[1,1] / (cm[1].sum() + 1e-9) * 100
            ret_rates.append(id_retention)
            rej_rates.append(ood_rejection)
            
        plt.plot(thresholds, rej_rates, label=f'{name} (Rejection)', color=colors[name], linewidth=2.5, linestyle=line_styles["Rejection"])
        plt.plot(thresholds, ret_rates, label=f'{name} (Retention)', color=colors[name], linewidth=2, alpha=0.6, linestyle=line_styles["Retention"])

    # Line only, NO TEXT as per user request
    plt.axvline(0.01, color='red', linestyle=':', alpha=0.6, linewidth=2)
    
    plt.xlabel('Entropy Threshold', fontsize=12, fontweight='bold')
    plt.ylabel('Rate (%)', fontsize=12, fontweight='bold')
    plt.title('Empirical Safety Trade-off Analysis: BCNN vs. ConvNeXt', fontsize=14, fontweight='bold', pad=15)
    plt.xlim(0.005, 0.02)
    plt.ylim(30, 100)
    
    # Minimize the legend to avoid overlapping curves
    plt.legend(fontsize=8, loc='upper right', frameon=True, prop={'size': 8.5}, labelspacing=0.4, handlelength=1.5)
    
    plt.tight_layout()
    plt.savefig('논문_그래프/2class_tradeoff_curves3.png', dpi=300, bbox_inches='tight')
    print("✅ Created: 논문_그래프/2class_tradeoff_curves3.png (Refined Title & Legend)")

if __name__ == "__main__": main()
