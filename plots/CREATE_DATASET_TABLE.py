import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

# Use system font for Korean
font_path = '/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc'
normal_font = fm.FontProperties(fname=font_path, size=14)

fig, ax = plt.subplots(figsize=(9, 3.5))
ax.axis('off')

col_labels = ["데이터 범주 (Domain)", "세부 구분 (Action)", "샘플 수 (Samples)"]
cell_text = [
    ["분포 내 (ID)", "정상 스쿼트 (Good)", "374"],
    ["분포 내 (ID)", "비정상 스쿼트 (Bad)", "338"],
    ["분포 밖 (OOD)", "알 수 없는 동작 (Unknown)", "298"],
    ["합계 (Total)", "-", "1,010"]
]

table = ax.table(cellText=cell_text, colLabels=col_labels, loc='center', cellLoc='center', colWidths=[0.3, 0.4, 0.3])
table.auto_set_font_size(False)
table.scale(1, 4.0)

for (row, col), cell in table.get_celld().items():
    cell.set_text_props(fontproperties=normal_font, color='black')

plt.tight_layout()
save_path = '/home/lee/bcnn/visuals/dataset_table_final.png'
plt.savefig(save_path, dpi=300, bbox_inches='tight')

# Sync to brain
import os
os.system(f'cp {save_path} /home/lee/.gemini/antigravity/brain/306f3976-3387-4240-a0ad-3f1228a08352/dataset_table_final.png')

print(f"Dataset table image generated at {save_path}")
