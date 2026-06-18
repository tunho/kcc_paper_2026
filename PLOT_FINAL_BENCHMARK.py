import json
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

def main():
    models = ["BCNN1D", "ResNet1D", "ConvNeXt1D", "Transformer1D", "Mamba1D"]
    
    # Official Verified Results from MASTER_MANUSCRIPT_BENCHMARK.py
    accuracy = [86.85, 86.92, 90.10, 88.04, 88.42]
    auroc_ent = [74.77, 70.47, 73.36, 57.11, 66.43]
    auroc_eng = [75.13, 68.90, 72.52, 56.24, 64.94]

    x = np.arange(len(models))
    width = 0.25  # the width of the bars

    sns.set_theme(style="whitegrid")
    # 논문용으로 최적화된 더 작고 컴팩트한 비율 (8 x 4.5)
    fig, ax = plt.subplots(figsize=(8, 4.5))

    # Bar 너비를 조금 줄여서 타이트하게 배치
    rects1 = ax.bar(x - width, accuracy, width, label='Accuracy (ID)', color='#4A90E2', alpha=0.9)
    rects2 = ax.bar(x, auroc_ent, width, label='AUROC (OOD: Entropy)', color='#F5A623', alpha=0.9)
    rects3 = ax.bar(x + width, auroc_eng, width, label='AUROC (OOD: Energy)', color='#7ED321', alpha=0.9)

    ax.set_ylabel('Performance (%)', fontsize=11, fontweight='bold')
    # 제목 폰트 크기와 여백 축소
    ax.set_title('ID Classification and OOD Detection Performance', fontsize=12, fontweight='bold', pad=10)
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=10, fontweight='bold')
    ax.set_ylim(40, 110) # 범례를 위한 상단 여유 공간 확보 (105 -> 110)
    # 범례 위치를 오른쪽 위로 옮기고 폰트 크기 소폭 축소
    ax.legend(fontsize=8, loc='upper right', frameon=True)

    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f'{height:.1f}',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 2),  # 2 points vertical offset (더 타이트하게)
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=8, fontweight='bold')

    autolabel(rects1)
    autolabel(rects2)
    autolabel(rects3)

    plt.tight_layout()
    # 논문_그래프 폴더에 직접 저장하도록 변경
    plt.savefig('논문_그래프/final_5model_benchmark.png', dpi=300, bbox_inches='tight')
    print("✅ Final 3-Metric Benchmark plot generated: final_5model_benchmark.png")

if __name__ == "__main__":
    main()
