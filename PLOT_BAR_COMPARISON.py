import matplotlib.pyplot as plt
import seaborn as sns
import os

def generate_bar_chart():
    # Data from the verified 0.01 threshold at 80% ID retention
    models = ['ConvNeXt1D\n(Deterministic)', 'BCNN1D\n(Bayesian)']
    rejection_rates = [40.94, 47.65]
    colors = ['#F5A623', '#4A90E2']

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(6, 5))

    # Create bars
    bars = ax.bar(models, rejection_rates, color=colors, width=0.5, edgecolor='black', linewidth=1.5)

    # Add text annotations on top of the bars
    for bar in bars:
        height = bar.get_height()
        ax.annotate(f'{height:.2f}%',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 5),  # 5 points vertical offset
                    textcoords="offset points",
                    ha='center', va='bottom', fontweight='bold', fontsize=12)

    # Draw a line between the two bar heights to show the margin
    ax.plot([0, 1], [40.94, 40.94], color='red', linestyle='--', alpha=0.5)
    
    # Annotate the gap
    mid_x = 0.5
    ax.annotate('+6.71%p Margin', xy=(mid_x, 44), xytext=(mid_x, 45),
                ha='center', va='center', fontweight='bold', color='red',
                bbox=dict(facecolor='white', edgecolor='red', boxstyle='round,pad=0.3'))
    
    # Arrow for the gap
    ax.annotate('', xy=(1, 47.65), xytext=(1, 40.94),
                arrowprops=dict(arrowstyle='<->', color='red', lw=1.5))

    # Styling
    ax.set_ylabel('OOD Rejection Rate (%)', fontsize=12, fontweight='bold')
    ax.set_title('OOD Rejection at 80% ID Retention\n(Operating Threshold: 0.01)', fontsize=13, fontweight='bold', pad=15)
    ax.set_ylim(0, 60)

    plt.tight_layout()
    os.makedirs('논문_그래프', exist_ok=True)
    plt.savefig('논문_그래프/iso_retention_bar.png', dpi=300, bbox_inches='tight')
    print("✅ Created: 논문_그래프/iso_retention_bar.png")

if __name__ == "__main__":
    generate_bar_chart()
