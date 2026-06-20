import json
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

def get_stats_with_ci95(data_list, limit_high):
    means = []
    lowers = []
    uppers = []
    t_val = 2.776 # 95% CI for df=4 (N=5)
    
    for scores in data_list:
        m = np.mean(scores)
        s = np.std(scores, ddof=1) if len(scores) > 1 else 0
        ci = t_val * (s / np.sqrt(len(scores)))
        
        means.append(m)
        lowers.append(max(0, m - ci))
        uppers.append(min(limit_high, m + ci))
        
    return np.array(means), np.array(lowers), np.array(uppers)

def plot_mc_samples():
    with open("results/ablation_mc_samples.json", "r") as f: data = json.load(f)
    x_vals, results = data["samples"], data["results"]
    
    acc_m, acc_l, acc_u = get_stats_with_ci95(results["Accuracy"], 100.0)
    ent_m, ent_l, ent_u = get_stats_with_ci95(results["AUROC_Entropy"], 1.0)
    eng_m, eng_l, eng_u = get_stats_with_ci95(results["AUROC_Energy"], 1.0)
    
    sns.set_theme(style="whitegrid")
    fig, ax1 = plt.subplots(figsize=(8, 7.5))
    
    color1 = '#4A90E2' # Blue
    ax1.set_xlabel('Number of MC Dropout Samples', fontsize=11, fontweight='bold')
    ax1.set_ylabel('Accuracy (%)', color=color1, fontsize=11, fontweight='bold')
    ax1.errorbar(x_vals, acc_m, yerr=[acc_m - acc_l, acc_u - acc_m], fmt='-o', color=color1, linewidth=2, capsize=4, elinewidth=1, label='Accuracy', zorder=3)
    ax1.tick_params(axis='y', labelcolor=color1)
    
    ax2 = ax1.twinx()
    color2 = '#F5A623' # Orange
    color3 = '#7ED321' # Green
    ax2.set_ylabel('AUROC', color='black', fontsize=11, fontweight='bold')
    
    ax2.errorbar(x_vals, ent_m, yerr=[ent_m - ent_l, ent_u - ent_m], fmt='-s', color=color2, linewidth=2, capsize=4, elinewidth=1, label='AUROC (Entropy)', zorder=4)
    ax2.errorbar(x_vals, eng_m, yerr=[eng_m - eng_l, eng_u - eng_m], fmt='-^', color=color3, linewidth=2, capsize=4, elinewidth=1, label='AUROC (Energy)', zorder=2)
    
    ax2.tick_params(axis='y', labelcolor='black')
    ax2.grid(False)
    
    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    lgd = ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=3, fontsize=9, frameon=True)
    
    plt.title("Impact of MC Dropout Samples on Performance (95% CI Bars)", fontsize=13, fontweight='bold', pad=15)
    plt.subplots_adjust(bottom=0.2)
    
    os.makedirs('논문_그래프', exist_ok=True)
    plt.savefig('논문_그래프/ablation_mc_samples_cibar.png', dpi=300, bbox_inches='tight', bbox_extra_artists=(lgd,))
    os.system('cp 논문_그래프/ablation_mc_samples_cibar.png /home/lee/.gemini/antigravity/brain/306f3976-3387-4240-a0ad-3f1228a08352/')

def plot_dropout_rates():
    with open("results/ablation_dropout.json", "r") as f: data = json.load(f)
    x_vals, results = data["dropout_rates"], data["results"]
    
    acc_m, acc_l, acc_u = get_stats_with_ci95(results["Accuracy"], 100.0)
    ent_m, ent_l, ent_u = get_stats_with_ci95(results["AUROC_Entropy"], 1.0)
    eng_m, eng_l, eng_u = get_stats_with_ci95(results["AUROC_Energy"], 1.0)
    
    sns.set_theme(style="whitegrid")
    fig, ax1 = plt.subplots(figsize=(8, 7.5))
    
    color1 = '#4A90E2' # Blue
    ax1.set_xlabel('Dropout Rate', fontsize=11, fontweight='bold')
    ax1.set_ylabel('Accuracy (%)', color=color1, fontsize=11, fontweight='bold')
    ax1.errorbar(x_vals, acc_m, yerr=[acc_m - acc_l, acc_u - acc_m], fmt='-o', color=color1, linewidth=2, capsize=4, elinewidth=1, label='Accuracy', zorder=3)
    ax1.tick_params(axis='y', labelcolor=color1)
    
    ax2 = ax1.twinx()
    color2 = '#F5A623' # Orange
    color3 = '#7ED321' # Green
    ax2.set_ylabel('AUROC', color='black', fontsize=11, fontweight='bold')
    
    ax2.errorbar(x_vals, ent_m, yerr=[ent_m - ent_l, ent_u - ent_m], fmt='-s', color=color2, linewidth=2, capsize=4, elinewidth=1, label='AUROC (Entropy)', zorder=4)
    ax2.errorbar(x_vals, eng_m, yerr=[eng_m - eng_l, eng_u - eng_m], fmt='-^', color=color3, linewidth=2, capsize=4, elinewidth=1, label='AUROC (Energy)', zorder=2)
    
    ax2.tick_params(axis='y', labelcolor='black')
    ax2.grid(False)
    
    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    lgd = ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=3, fontsize=9, frameon=True)
    
    plt.title("Impact of Dropout Rate on Performance (95% CI Bars)", fontsize=13, fontweight='bold', pad=15)
    plt.subplots_adjust(bottom=0.2)
    
    plt.savefig('논문_그래프/ablation_dropout_rates_cibar.png', dpi=300, bbox_inches='tight', bbox_extra_artists=(lgd,))
    os.system('cp 논문_그래프/ablation_dropout_rates_cibar.png /home/lee/.gemini/antigravity/brain/306f3976-3387-4240-a0ad-3f1228a08352/')

if __name__ == "__main__":
    plot_mc_samples()
    plot_dropout_rates()
