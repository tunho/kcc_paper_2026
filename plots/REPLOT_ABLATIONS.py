import json
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

def plot_mc_samples():
    with open("results/ablation_mc_samples.json", "r") as f: data = json.load(f)
    mc_samples_list, results = data["samples"], data["results"]
    
    sns.set_theme(style="whitegrid")
    fig, ax1 = plt.subplots(figsize=(8, 4.5))
    
    color1 = '#4A90E2' # Blue
    ax1.set_xlabel('Number of MC Dropout Samples', fontsize=11, fontweight='bold')
    ax1.set_ylabel('Accuracy (%)', color=color1, fontsize=11, fontweight='bold')
    ax1.plot(mc_samples_list, results["Accuracy"], marker='o', color=color1, linewidth=2, label='Accuracy', zorder=3)
    ax1.tick_params(axis='y', labelcolor=color1)
    
    # 깔끔한 배경을 위한 수동 눈금 설정 (총 6개 막대 간격)
    ax1.set_ylim(85.0, 87.5)
    ax1.set_yticks(np.linspace(85.0, 87.5, 6))
    
    ax2 = ax1.twinx()
    color2 = '#F5A623' # Orange
    color3 = '#7ED321' # Green
    ax2.set_ylabel('AUROC', color='black', fontsize=11, fontweight='bold')
    ax2.plot(mc_samples_list, results["AUROC_Entropy"], marker='s', color=color2, linewidth=2, label='AUROC (Entropy)', zorder=4)
    # 아이콘 짤림 방지를 위해 점선(--)을 실선(-)으로 통일
    ax2.plot(mc_samples_list, results["AUROC_Energy"], marker='^', color=color3, linewidth=2, linestyle='-', label='AUROC (Energy)', zorder=2)
    ax2.tick_params(axis='y', labelcolor='black')
    ax2.grid(False) # ax2의 그리드는 끔 (선 겹침 방지)
    
    ax2.set_ylim(0.730, 0.755)
    ax2.set_yticks(np.linspace(0.730, 0.755, 6))
    
    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    lgd = ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=3, fontsize=9, frameon=True)
    
    plt.title("Impact of MC Dropout Samples on Performance", fontsize=13, fontweight='bold', pad=15)
    plt.subplots_adjust(bottom=0.2)
    plt.savefig('논문_그래프/ablation_mc_samples.png', dpi=300, bbox_inches='tight', bbox_extra_artists=(lgd,))

def plot_dropout_rates():
    with open("results/ablation_dropout.json", "r") as f: data = json.load(f)
    dropout_rates, results = data["dropout_rates"], data["results"]
    
    sns.set_theme(style="whitegrid")
    fig, ax1 = plt.subplots(figsize=(8, 4.5))
    
    color1 = '#4A90E2' # Blue
    ax1.set_xlabel('Dropout Rate', fontsize=11, fontweight='bold')
    ax1.set_ylabel('Accuracy (%)', color=color1, fontsize=11, fontweight='bold')
    ax1.plot(dropout_rates, results["Accuracy"], marker='o', color=color1, linewidth=2, label='Accuracy', zorder=3)
    ax1.tick_params(axis='y', labelcolor=color1)
    
    # 깔끔한 배경선(그리드)을 위해 MC플롯과 동일하게 7개의 눈금 간격으로 정확히 매칭
    ax1.set_ylim(83.0, 89.0)
    ax1.set_yticks(np.linspace(83.0, 89.0, 7))
    
    ax2 = ax1.twinx()
    color2 = '#F5A623' # Orange
    color3 = '#7ED321' # Green
    ax2.set_ylabel('AUROC', color='black', fontsize=11, fontweight='bold')
    ax2.plot(dropout_rates, results["AUROC_Entropy"], marker='s', color=color2, linewidth=2, label='AUROC (Entropy)', zorder=4)
    # 아이콘 짤림 방지를 위해 실선으로 통일
    ax2.plot(dropout_rates, results["AUROC_Energy"], marker='^', color=color3, linewidth=2, linestyle='-', label='AUROC (Energy)', zorder=2)
    ax2.tick_params(axis='y', labelcolor='black')
    ax2.grid(False) # ax2의 이중 눈금선 제거
    
    # AUROC Y축 간격을 ax1과 동일하게 7개로 맞춰 배경선 일치
    ax2.set_ylim(0.50, 0.80)
    ax2.set_yticks(np.linspace(0.50, 0.80, 7))
    
    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    lgd = ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=3, fontsize=9, frameon=True)
    
    plt.title("Impact of Dropout Rate on Performance", fontsize=13, fontweight='bold', pad=15)
    plt.subplots_adjust(bottom=0.2)
    plt.savefig('논문_그래프/ablation_dropout_rates.png', dpi=300, bbox_inches='tight', bbox_extra_artists=(lgd,))

if __name__ == "__main__":
    plot_mc_samples()
    plot_dropout_rates()
