import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

font_path_bold = '/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc'
font_path_regular = '/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc'

bold_font = fm.FontProperties(fname=font_path_bold, size=16)
normal_font = fm.FontProperties(fname=font_path_regular, size=14)

fig, ax = plt.subplots(figsize=(12, 2.5))
ax.axis('off')

col_labels = ["구  분", "(a) 정상 스쿼트", "(b) 비정상 스쿼트", "(c) 알 수 없는 동작"]
cell_text = [
    ["데이터 분포", "In-Distribution (ID)", "In-Distribution (ID)", "Out-of-Distribution (OOD)"],
    ["자세 판별", "정상 (O)", "비정상 (X)", "판독 불가 (오분류 위험)"],
    ["예측 불확실성", "낮음 (Low)", "낮음 (Low)", "높음 (High)"]
]

table = ax.table(cellText=cell_text, colLabels=col_labels, loc='center', cellLoc='center', colWidths=[0.14, 0.28, 0.28, 0.28])
table.auto_set_font_size(False)
table.scale(1, 4.0)

for (row, col), cell in table.get_celld().items():
    cell.set_text_props(fontproperties=normal_font, color='black')

plt.tight_layout()
plt.savefig('/home/lee/.gemini/antigravity/brain/306f3976-3387-4240-a0ad-3f1228a08352/squat_table_plain.png', dpi=300, bbox_inches='tight')
cp_cmd = "cp /home/lee/.gemini/antigravity/brain/306f3976-3387-4240-a0ad-3f1228a08352/squat_table_plain.png /home/lee/bcnn/squat_table_final.png"
import os
os.system(cp_cmd)
print("B&W table generated at /home/lee/bcnn/squat_table_final.png")
