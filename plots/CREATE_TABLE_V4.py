import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

font_path = '/tmp/NanumGothic-Bold.ttf'
bold_font = fm.FontProperties(fname=font_path, size=16)
normal_font = fm.FontProperties(fname=font_path, size=14)

fig, ax = plt.subplots(figsize=(10, 2.8))
ax.axis('off')

col_labels = ["구  분", "(a) 정상 스쿼트", "(b) 비정상 스쿼트", "(c) 알 수 없는 동작"]
cell_text = [
    ["데이터 분포", "In-Distribution (ID)", "In-Distribution (ID)", "Out-of-Distribution (OOD)"],
    ["자세 판별", "정상 (O)", "비정상 (X)", "판독 불가 (오분류 위험)"],
    ["예측 불확실성", "낮음 (Low)", "낮음 (Low)", "높음 (High)"]
]

table = ax.table(cellText=cell_text, colLabels=col_labels, loc='center', cellLoc='center', colWidths=[0.16, 0.28, 0.28, 0.28])
table.auto_set_font_size(False)
table.scale(1, 3.5)

for (row, col), cell in table.get_celld().items():
    if row == 0 or col == 0:
        cell.set_text_props(fontproperties=bold_font)
        cell.set_facecolor('#f8f9fa')
    else:
        cell.set_text_props(fontproperties=normal_font)
        text = cell.get_text().get_text()
        # Highlight specific outcomes
        if '(O)' in text:
            cell.set_text_props(color='#1d4ed8')  # Blue
        elif '(X)' in text or '높음' in text or '불가' in text:
            cell.set_text_props(color='#b91c1c')  # Red

plt.tight_layout()
plt.savefig('/home/lee/.gemini/antigravity/brain/306f3976-3387-4240-a0ad-3f1228a08352/squat_table_python.png', dpi=300, bbox_inches='tight')
print("Python table generated successfully at squat_table_python.png")
