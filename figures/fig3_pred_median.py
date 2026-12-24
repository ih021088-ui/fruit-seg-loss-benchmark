# 261024 중앙값 예시판(fig3_pred_parts.py 복사본): cache_fig3_median.* 사용, 출력 fig3_pred_median.png.
# 261024 구성 손실 대 결합 손실판(fig3_pred.py 복사본): cache_fig3_parts.* 사용, 행 이름 '구성 손실'·'결합 손실', 출력 fig3_pred_parts.png.
# 261024 100에폭 450런 실측판(261020_그림수정/fig3_pred.py 복사본, 같은 폴더의 cache_fig3.npz 사용).
# v7 원고 편집본에 맞춤: 아래 행 이름 '전체 10종 1위', 원고 그림 크기(1401×850px = 8.9×5.4cm)에 맞춰 높이를 고정하고 그림 묶음을 가운데에 둠(글자 크기 유지).
# 261020 그림 3 다시 그리기: 5fold_sweep/pred_examples_5fold.py 의 배치 부분 복사본. 겹침 이미지는 pred_cache_fig3.py 가 만든 cache_fig3.npz.
# 바꾼 것: 함초롬돋움, 폭 8.9cm(=원고 삽입 크기, 글자 pt = 지면 pt), 과실·행 이름 9pt, 손실 이름·Dice 8.5pt(이전 8.5·8·7.5pt, Noto Sans), 여백을 줄여 높이 유지.
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
FRUITS = [('blueberry', '블루베리'), ('peach', '복숭아'), ('grape', '포도')]
COL_W_IN, FONT = 8.9 / 2.54, 9

font_manager.fontManager.addfont(str(Path.home() / '.local/share/fonts/HCRDotum-Regular.ttf'))
plt.rcParams['font.family'] = 'HCR Dotum'

cache = np.load(HERE / 'cache_fig3_median.npz')
titles = json.load(open(HERE / 'cache_fig3_median_titles.json', encoding='utf-8'))
rows = {(k, kind): (cache[f'{k}__{kind}'], titles[f'{k}__{kind}']) for k, _ in FRUITS for kind in ('single', 'top1')}

ratios = [rows[(k, 'single')][0].shape[1] / rows[(k, 'single')][0].shape[0] for k, _ in FRUITS]
LEFT_IN, GAP_IN, TOP_IN, LAB_IN, ROWGAP_IN = 0.21, 0.04, 0.17, 0.31, 0.03
fig_h = 850 / 400
hp = (fig_h - TOP_IN - 2 * LAB_IN - ROWGAP_IN) / 2
x_start = (COL_W_IN - (LEFT_IN + GAP_IN * 2 + sum(ratios) * hp)) / 2 + LEFT_IN
fig = plt.figure(figsize=(COL_W_IN, fig_h))
for i, kind in enumerate(['single', 'top1']):
    y_top = fig_h - TOP_IN - i * (hp + LAB_IN + ROWGAP_IN)
    x = x_start
    for j, (key, ko) in enumerate(FRUITS):
        wp = ratios[j] * hp
        ax = fig.add_axes([x / COL_W_IN, (y_top - hp) / fig_h, wp / COL_W_IN, hp / fig_h])
        ov, title = rows[(key, kind)]
        ax.imshow(ov, aspect='auto'); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xlabel(title, fontsize=FONT - 0.5, labelpad=1.0, linespacing=1.1)
        if i == 0:
            ax.set_title(ko, fontsize=FONT, pad=1.5)
        if j == 0:
            ax.set_ylabel('구성 손실' if kind == 'single' else '결합 손실', fontsize=FONT, labelpad=1.5)
        x += wp + GAP_IN

out = HERE / 'fig3_pred_median.png'
fig.savefig(out, dpi=400)
w, h = Image.open(out).size
print('saved', out, w, h, f'{w / 400 * 2.54:.2f} x {h / 400 * 2.54:.2f} cm')
