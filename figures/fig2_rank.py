# 261024 100에폭 450런 실측판(261020_그림수정/fig2_rank.py 복사본). 입력을 analysis_100ep 로 바꾸고,
# 모양은 v7 원고에 들어간 교수님 편집본(1401×598px: 눈금 두 줄·회전 없음, 단일/복합 사이 점선, 정수 가로 격자, 세로축 이름 한 줄)에 맞춤.
# 261020 그림 2 다시 그리기: 5fold_sweep/analyze_5fold.py 의 그림 2 부분을 복사해 교수님 피드백(17차) 반영.
# 바꾼 것: 함초롬돋움, 폭 8.9cm(=원고 삽입 크기, 글자 pt = 지면 pt), 글씨 9pt, 눈금 덜 기울임, 눈금 색 통일,
#          x축 아래 "단일 손실"/"복합 손실" 묶음 괄호선. 순위는 analysis/table2_fruit_dice.csv(과실별 모델 3개·5겹 평균)에서 계산.
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import pandas as pd
from PIL import Image

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / '261020_5fold_100ep' / 'analysis_100ep' / 'table2_fruit_dice.csv'
COL_W_IN = 8.9 / 2.54
H_IN = 598 / 400     # v7 원고에 들어간 그림 2 높이(px/dpi)
FONT = 9

font_manager.fontManager.addfont(str(Path.home() / '.local/share/fonts/HCRDotum-Regular.ttf'))
plt.rcParams['font.family'] = 'HCR Dotum'
plt.rcParams['axes.unicode_minus'] = False

LOSSES = ['IoU', 'Dice', 'BCE', 'Focal', 'IoUDice', 'IoUBCE', 'IoUFocal', 'DiceBCE', 'DiceFocal', 'BCEFocal']
FRUITS = ['블루베리', '복숭아', '포도']

t = pd.read_csv(SRC, encoding='utf-8-sig', index_col='loss').loc[LOSSES, FRUITS]
pf = t.rank(ascending=False)   # 1 = 최고

fig = plt.figure(figsize=(COL_W_IN, H_IN))
ax = fig.add_axes([0.1, 0.35, 0.89, 0.50])
for fr, mk in [('블루베리', 'o'), ('복숭아', 's'), ('포도', '^')]:
    ax.plot(range(len(LOSSES)), pf[fr], marker=mk, markersize=4, label=fr, linewidth=1.3)
LAB = [l if l in ('IoU', 'Dice', 'BCE', 'Focal') else l.replace('Dice', '\nDice').replace('BCE', '\nBCE').replace('Focal', '\nFocal').lstrip('\n') for l in LOSSES]
ax.set_xticks(range(len(LOSSES)), LAB, fontsize=FONT - 0.8, linespacing=1.0, va='top')
ax.tick_params(axis='x', pad=1.5, length=0)
ax.set_yticks([1, 4, 7, 10]); ax.set_yticks(range(1, 11), minor=True)
ax.tick_params(axis='y', labelsize=FONT, pad=1.5, length=2); ax.tick_params(axis='y', which='minor', length=1.2)
ax.set_ylim(10.4, 0.6)
ax.set_xlim(-0.45, len(LOSSES) - 0.55)
ax.set_ylabel('Dice 순위 (1 = 최고)', fontsize=FONT, labelpad=2)
ax.legend(fontsize=FONT, ncol=3, loc='lower center', bbox_to_anchor=(0.5, 0.98), frameon=False,
          handlelength=1.6, columnspacing=1.2, borderaxespad=0.1)
ax.grid(axis='y', which='both', alpha=0.35, linewidth=0.5)
ax.axvline(3.5, color='gray', linestyle=':', linewidth=0.8)

tr = ax.get_xaxis_transform()
Y = -0.46
for (a, b, name) in [(0, 3, '단일 손실'), (4, 9, '복합 손실')]:
    x0, x1 = a - 0.38, b + 0.38
    ax.plot([x0, x0, x1, x1], [Y + 0.05, Y, Y, Y + 0.05], color='black', linewidth=0.7, transform=tr, clip_on=False)
    ax.text((a + b) / 2, Y - 0.04, name, ha='center', va='top', fontsize=FONT, transform=tr)

out = HERE / 'fig2_rank.png'
fig.savefig(out, dpi=400)
w, h = Image.open(out).size
print('saved', out, w, h, f'{w / 400 * 2.54:.2f} x {h / 400 * 2.54:.2f} cm')
