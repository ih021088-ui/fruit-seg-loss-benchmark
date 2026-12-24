# 5겹 교차검증 450런(3과실×3모델×손실 10종×5겹)의 시험 지표를 모아 원고 표·검정을 만드는 집계 스크립트.
# 곽동신 261006_논문2차수정/analyze_a02.py 의 계산을 그대로 따르고 «시드 평균»만 «겹 평균»으로 바꿨다.
# 겹 1: 포도는 이 스윕, 블루베리·복숭아는 기존 시드 3407 런(설정이 DATASET.ROOT·SAVE_DIR 말고 같음, 분할도 겹 1과 같음).
import hashlib
import itertools
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
K = Path('/data/project/2026summer/kds0206/cycles')
FOLD1 = {'peach': K / '260929_정보과학회_손실함수/sweep/runs', 'blueberry': K / '260930_전체보강/sweep/runs'}
OUT = HERE / 'analysis'
OUT.mkdir(exist_ok=True)
FMT = '%.17g'

for f in font_manager.findSystemFonts():
    if 'NotoSansCJK-Regular' in f:
        font_manager.fontManager.addfont(f)
plt.rcParams['font.family'] = 'Noto Sans CJK JP'
plt.rcParams['axes.unicode_minus'] = False

LOSSES = ['IoU', 'Dice', 'BCE', 'Focal', 'IoUDice', 'IoUBCE', 'IoUFocal', 'DiceBCE', 'DiceFocal', 'BCEFocal']
SINGLE = ['IoU', 'Dice', 'BCE', 'Focal']
COMBO = ['IoUDice', 'IoUBCE', 'IoUFocal', 'DiceBCE', 'DiceFocal', 'BCEFocal']
MODELS = {'ccaseg_uniformer_s': 'CCASeg+UniFormer-S', 'lightham_mit_b2': 'LightHam+MiT-B2',
          'lightham_uniformer_s': 'LightHam+UniFormer-S'}
FRUITS = {'blueberry': '블루베리', 'peach': '복숭아', 'grape': '포도'}
METRICS = ['Dice', 'IoU', 'Precision', 'Recall']
PAT = re.compile(r'^(peach|grape|blueberry)_(' + '|'.join(MODELS) + r')_Bin(\w+?)_s3407(?:_f(\d))?$')


def row(d, fold):
    m = PAT.match(d.name)
    t = json.loads((d / 'test_metrics.json').read_text())
    return dict(fruit=m[1], model=m[2], loss=m[3], fold=fold, run=str(d),
                Dice=t['fg_Dice'], IoU=t['fg_IoU'], Precision=t['fg_Precision'], Recall=t['fg_Recall'], n_test=t['n_images'])


rows = []
for d in sorted((HERE / 'runs').iterdir()):
    m = PAT.match(d.name)
    if m and m[4] and (d / 'test_metrics.json').exists():
        rows.append(row(d, int(m[4])))
for fruit, rd in FOLD1.items():
    for d in sorted(rd.iterdir()):
        m = PAT.match(d.name)
        if m and m[1] == fruit and m[4] is None and m[3] in LOSSES and (d / 'test_metrics.json').exists():
            rows.append(row(d, 1))
runs = pd.DataFrame(rows)
runs = runs[runs.loss.isin(LOSSES)]
runs.to_csv(OUT / 'runs_all.csv', index=False, encoding='utf-8-sig', float_format=FMT)
comp = runs.groupby(['fruit', 'fold']).size().unstack('fold')
assert (comp == len(MODELS) * len(LOSSES)).all().all(), comp
assert len(runs) == 450 and not runs.duplicated(['fruit', 'model', 'loss', 'fold']).any()
fp = hashlib.sha1('\n'.join(sorted(runs.run)).encode()).hexdigest()[:12]
(OUT / 'runs_fingerprint.txt').write_text(f'{fp} {len(runs)}\n', encoding='utf-8')

# 블록(과실×모델)별 손실 평균·표준편차 (겹 5개)
g = runs.groupby(['fruit', 'model', 'loss'])
tab = g[METRICS].mean().add_suffix('_mean').join(g[METRICS].std(ddof=1).add_suffix('_sd')).join(g.size().rename('n_folds')).reset_index()
tab.to_csv(OUT / 'table_fruit_model_loss.csv', index=False, encoding='utf-8-sig', float_format=FMT)
blk = tab.set_index(['fruit', 'model', 'loss'])[[m + '_mean' for m in METRICS]]
blk.columns = METRICS

# 원고 표 2: 과실별 Dice(모델 3개·5겹 평균), 전체 평균±SD(9블록)
fm = blk['Dice'].unstack('loss').reindex(columns=LOSSES).groupby(level='fruit').mean().reindex(list(FRUITS))
overall = blk.groupby(level='loss')[METRICS].agg(['mean', 'std']).reindex(LOSSES)
overall.columns = [f'{a}_{b}' for a, b in overall.columns]


def top3(s):
    order = s.dropna().sort_values(ascending=False).index[:3]
    return pd.Series({l: 3 - i for i, l in enumerate(order)}).reindex(LOSSES).fillna(0).astype(int)


score = {}
for metric in METRICS:
    wide = blk[metric].unstack('loss').reindex(columns=LOSSES)
    score[metric] = sum(top3(s) for _, s in wide.iterrows())
score = pd.DataFrame(score)
t2 = fm.T.rename(columns=FRUITS).join(overall[['Dice_mean', 'Dice_std']]).join(score['Dice'].rename('Dice_rank_score'))
t2['type'] = ['단일' if l in SINGLE else '복합' for l in t2.index]
t2.to_csv(OUT / 'table2_fruit_dice.csv', encoding='utf-8-sig', float_format=FMT)
score.to_csv(OUT / 'table_rank_score.csv', encoding='utf-8-sig')
overall.to_csv(OUT / 'table_overall_loss.csv', encoding='utf-8-sig', float_format=FMT)

# 3.1 단일 vs 복합 (블록 군평균, Wilcoxon 양측)
sc = []
for metric in METRICS:
    w = blk[metric].unstack('loss')
    s_, c_ = w[SINGLE].mean(axis=1), w[COMBO].mean(axis=1)
    sc.append(dict(metric=metric, n_blocks=len(w), single_mean=s_.mean(), combo_mean=c_.mean(), diff=(c_ - s_).mean(),
                   combo_higher_blocks=int((c_ > s_).sum()), wilcoxon_p=stats.wilcoxon(c_, s_).pvalue,
                   best_is_combo_blocks=int((w[COMBO].max(axis=1) > w[SINGLE].max(axis=1)).sum()),
                   best_minus_combo_mean=(w[LOSSES].max(axis=1) - c_).mean()))
sc = pd.DataFrame(sc)
sc.to_csv(OUT / 'table_single_vs_combo.csv', index=False, encoding='utf-8-sig', float_format=FMT)
fl = []
for fr, gg in blk['Dice'].unstack('loss').groupby(level='fruit'):
    fl.append(dict(fruit=FRUITS[fr], single=gg[SINGLE].mean(axis=1).mean(), combo=gg[COMBO].mean(axis=1).mean()))
fl = pd.DataFrame(fl).assign(diff=lambda d: d.combo - d.single)
fl.to_csv(OUT / 'table_fruit_level_diff.csv', index=False, encoding='utf-8-sig', float_format=FMT)

# 복합 vs 자기 구성 단일
parts = {'IoUDice': ('IoU', 'Dice'), 'IoUBCE': ('IoU', 'BCE'), 'IoUFocal': ('IoU', 'Focal'),
         'DiceBCE': ('Dice', 'BCE'), 'DiceFocal': ('Dice', 'Focal'), 'BCEFocal': ('BCE', 'Focal')}
wD = blk['Dice'].unstack('loss')
cp = pd.DataFrame([dict(combo=c, above_parts_mean=int((wD[c] > (wD[a] + wD[b]) / 2).sum()),
                        above_both_parts=int((wD[c] > wD[[a, b]].max(axis=1)).sum())) for c, (a, b) in parts.items()])
cp.to_csv(OUT / 'table_combo_vs_parts.csv', index=False, encoding='utf-8-sig')

# 3.2 Friedman + Nemenyi
def nemenyi_p(r, k, n):
    se = np.sqrt(k * (k + 1) / (6.0 * n))
    P = pd.DataFrame(1.0, index=r.index, columns=r.index)
    for a, b in itertools.combinations(r.index, 2):
        P.loc[a, b] = P.loc[b, a] = float(stats.studentized_range.sf(abs(r[a] - r[b]) / se * np.sqrt(2), k, np.inf))
    return P


fr_rows, sig = [], []
for design, key in [('블록=과실×모델(5겹 평균)', ['fruit', 'model']), ('블록=과실×모델×겹', ['fruit', 'model', 'fold'])]:
    for metric in METRICS:
        w = runs.pivot_table(index=key, columns='loss', values=metric).reindex(columns=LOSSES)
        n, k = w.shape
        chi2, p = stats.friedmanchisquare(*[w[c].values for c in LOSSES])
        r = w.rank(axis=1, ascending=False).mean()
        cd = stats.studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2) * np.sqrt(k * (k + 1) / (6.0 * n))
        fr_rows.append(dict(design=design, metric=metric, n_blocks=n, chi2=chi2, p=p, kendall_W=chi2 / (n * (k - 1)), CD05=cd,
                            best=r.idxmin(), best_avg_rank=r.min(), worst=r.idxmax(), worst_avg_rank=r.max(),
                            **{f'rank_{l}': r[l] for l in LOSSES}))
        P = nemenyi_p(r, k, n)
        for a, b in itertools.combinations(LOSSES, 2):
            if P.loc[a, b] < 0.05:
                sig.append(dict(design=design, metric=metric, better=a if r[a] < r[b] else b, worse=b if r[a] < r[b] else a, p=P.loc[a, b]))
fried = pd.DataFrame(fr_rows)
fried.to_csv(OUT / 'table_friedman.csv', index=False, encoding='utf-8-sig', float_format=FMT)
sig = pd.DataFrame(sig)
sig.to_csv(OUT / 'table_nemenyi_sig.csv', index=False, encoding='utf-8-sig', float_format=FMT)

# 3.3 과실별 1위, 겹별 1위, 과실 간 Kendall τ
tops = []
for fr, s in fm.iterrows():
    o = s.sort_values(ascending=False)
    tops.append(dict(fruit=FRUITS[fr], top1=o.index[0], top1_val=o.iloc[0], top2=o.index[1], top2_val=o.iloc[1],
                     top3=o.index[2], gap12=o.iloc[0] - o.iloc[1], best_single=s[SINGLE].idxmax(), best_single_val=s[SINGLE].max()))
tops = pd.DataFrame(tops)
tops.to_csv(OUT / 'table_fruit_top.csv', index=False, encoding='utf-8-sig', float_format=FMT)
ft = []
for (fr, fo), gg in runs.groupby(['fruit', 'fold']):
    o = gg.pivot_table(index='model', columns='loss', values='Dice').mean().sort_values(ascending=False)
    ft.append(dict(fruit=FRUITS[fr], fold=fo, top1=o.index[0], top1_val=o.iloc[0], top2=o.index[1], gap=o.iloc[0] - o.iloc[1]))
ft = pd.DataFrame(ft)
ft.to_csv(OUT / 'table_fold_top1.csv', index=False, encoding='utf-8-sig', float_format=FMT)
taus = pd.DataFrame([dict(a=FRUITS[a], b=FRUITS[b], tau=stats.kendalltau(fm.loc[a], fm.loc[b]).statistic,
                          p=stats.kendalltau(fm.loc[a], fm.loc[b]).pvalue) for a, b in itertools.combinations(fm.index, 2)])
taus.to_csv(OUT / 'table_fruit_kendall.csv', index=False, encoding='utf-8-sig', float_format=FMT)

# 그림 2: 과실별 Dice 순위 (단 폭 3.46인치, 원고와 같은 모양)
pf = fm.rank(axis=1, ascending=False)
fig, ax = plt.subplots(figsize=(3.46, 1.85))
for fr, mk in [('blueberry', 'o'), ('peach', 's'), ('grape', '^')]:
    ax.plot(range(len(LOSSES)), pf.loc[fr, LOSSES], marker=mk, markersize=4.5, label=FRUITS[fr], linewidth=1.4)
ax.set_xticks(range(len(LOSSES)), LOSSES, rotation=45, ha='right', fontsize=8)
for i, l in enumerate(LOSSES):
    if l in SINGLE:
        ax.get_xticklabels()[i].set_color('#666666')
ax.set_yticks(range(1, len(LOSSES) + 1)); ax.tick_params(axis='y', labelsize=8)
ax.invert_yaxis()
ax.set_ylabel('Dice 순위 (1 = 최고)', fontsize=8.5)
ax.legend(fontsize=8, ncol=3, loc='lower center', bbox_to_anchor=(0.5, 1.0), frameon=False, handlelength=1.5, columnspacing=1.0)
ax.grid(alpha=0.3, linewidth=0.5)
fig.tight_layout(pad=0.3)
fig.savefig(OUT / 'fig_paper_rank.png', dpi=400)
plt.close(fig)

pd.set_option('display.width', 200)
print('런', len(runs), '지문', fp)
print('\n[표 2] 과실별 Dice·전체 평균±SD·Dice 순위 점수'); print(t2.round(4).to_string())
print('\n[순위 점수 지표별]'); print(score.to_string())
print('\n[단일 vs 복합]'); print(sc.round(4).to_string())
print('\n[과실 수준 복합−단일]'); print(fl.round(4).to_string())
print('\n[복합 vs 구성 단일]'); print(cp.to_string())
print('\n[Friedman]'); print(fried[['design', 'metric', 'n_blocks', 'chi2', 'p', 'kendall_W', 'CD05', 'best', 'best_avg_rank', 'worst', 'worst_avg_rank']].round(4).to_string())
print('\n[Nemenyi p<0.05, 블록=과실×모델]'); print(sig[sig.design.str.contains('5겹 평균')].round(4).to_string() if len(sig) else '없음')
print('\n[Nemenyi p<0.05, 블록=과실×모델×겹, Dice]'); print(sig[(sig.design.str.contains('×겹')) & (sig.metric == 'Dice')].round(4).to_string() if len(sig) else '없음')
print('\n[과실별 1위]'); print(tops.round(4).to_string())
print('\n[겹별 1위]'); print(ft.round(4).to_string())
print('\n[Kendall τ]'); print(taus.round(3).to_string())
