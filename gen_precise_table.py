import matplotlib.pyplot as plt
import pandas as pd

# Data from official benchmark results
data = {
    "Model": ["ConvNeXt1D", "Mamba1D", "Transformer1D", "ResNet1D", "BCNN1D"],
    "ID Accuracy (%)": [90.10, 88.42, 88.04, 86.92, 86.85],
    "Entropy AUROC (%)": [73.36, 66.43, 57.11, 70.47, 74.77],
    "Energy AUROC (%)": [72.52, 64.94, 56.24, 68.90, 75.13]
}

df = pd.DataFrame(data)

# Rounding for the table
df = df.round(1)

fig, ax = plt.subplots(figsize=(10, 3))
ax.axis('off')

# Custom table colors
header_color = '#eeeeee'
row_highlight = '#f1f8ff' # Light blue for BCNN

table = ax.table(cellText=df.values,
                 colLabels=df.columns,
                 cellLoc='center',
                 loc='center')

table.auto_set_font_size(False)
table.set_fontsize(11)
table.scale(1.2, 1.8)

# Styling
for i in range(len(df.columns)):
    # Header styling
    table[(0, i)].set_facecolor(header_color)
    table[(0, i)].set_text_props(weight='bold')
    
    # BCNN Row highlighting (BCNN is at index 4)
    table[(5, i)].set_facecolor(row_highlight)
    table[(5, i)].set_text_props(weight='bold')

# Bold top values
# ConvNeXt Accuracy (Row 1, Col 1), BCNN Ent (Row 5, Col 2), BCNN Eng (Row 5, Col 3)
table[(1, 1)].set_text_props(weight='bold')
table[(5, 2)].set_text_props(weight='bold')
table[(5, 3)].set_text_props(weight='bold')

plt.title("Table 1. Benchmark of ID classification and OOD detection performance", 
          fontsize=13, fontweight='bold', pad=30)

plt.tight_layout()
plt.savefig('논문_그래프/benchmark_table_precise.png', dpi=300, bbox_inches='tight')
print("✅ Precise benchmark table image saved: 논문_그래프/benchmark_table_precise.png")
