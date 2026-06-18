import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

# Setting up a typical Korean font that works on matplotlib (NanumGothic, etc., if available)
plt.rcParams['font.family'] = 'sans-serif'
try:
    plt.rc('font', family='NanumGothic')
except:
    pass

fig, ax = plt.subplots(figsize=(10, 3.5))

# Hide axes
ax.xaxis.set_visible(False)
ax.yaxis.set_visible(False)
ax.set_frame_on(False)

# Table data
col_labels = ["구 분", "(a) 정상 스쿼트", "(b) 비정상 스쿼트", "(c) 알 수 없는 동작"]
cell_text = [
    ["데이터 분포 (Domain)", "In-Distribution (ID)", "In-Distribution (ID)", "Out-of-Distribution (OOD)"],
    ["폐쇄-집합 자세 판별", "O (정상)", "X (비정상)", "- (판정 불가/오분류)"],
    ["예측 불확실성 (Entropy)", "낮음 (Low)", "낮음 (Low)", "높음 (High)"],
    ["BCNN 모델 최종 판정", "동작 분석 수행 (O)", "동작 분석 수행 (O)", "OOD 검출 및 기각 (X)"]
]

# Create table
table = ax.table(cellText=cell_text, colLabels=col_labels, loc='center', cellLoc='center', colWidths=[0.25, 0.25, 0.25, 0.25])

# Style the table
table.auto_set_font_size(False)
table.set_fontsize(14)
table.scale(1, 2.5)

# Style specific cells
for (row, col), cell in table.get_celld().items():
    if row == 0 or col == 0:
        cell.set_text_props(weight='bold')
        cell.set_facecolor('#f0f0f0')
    if row > 0 and col > 0:
        if 'O (' in cell.get_text().get_text() or 'O)' in cell.get_text().get_text():
            cell.set_text_props(color='blue', weight='bold')
        elif 'X (' in cell.get_text().get_text() or 'X)' in cell.get_text().get_text():
            cell.set_text_props(color='red', weight='bold')
        elif '높음' in cell.get_text().get_text():
            cell.set_text_props(color='red', weight='bold')
            
plt.tight_layout()
plt.savefig('/home/lee/.gemini/antigravity/brain/306f3976-3387-4240-a0ad-3f1228a08352/squat_label_table_v3.png', dpi=300, bbox_inches='tight')
print("Table saved successfully.")
