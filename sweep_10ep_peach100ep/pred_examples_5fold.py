# [5겹 반영판] 곽동신 261006_논문2차수정/pred_examples.py 복사본. 바꾼 것: 손실 선정은 5겹 집계(analysis/table_fruit_top.csv), 가중치는 겹 1(포도는 이 스윕 _f1, 블루베리·복숭아는 기존 시드 3407 런 = 겹 1), 확대 창은 원고에 들어간 정사각형 판(세로 ×0.75 없음), 출력은 analysis/.
# 논문 그림 3: 그림 1과 같은 시험 영상 3장에서 과실별 단일 최고 손실과 1위 손실의 예측 오류(초록 맞춤·빨강 잘못 칠함·파랑 놓침)를 단 폭 원크기로 그린다 (교수님 1006 지시 "실제 사례 키우기")
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image

REPO = '/data/project/2026summer/kds0206/semantic-segmentation'
sys.path.insert(0, REPO)
sys.path.insert(0, REPO + '/tools')
from semseg.models import *  # noqa: F401,F403
from semseg.datasets import *  # noqa: F401,F403
from semseg.augmentations import get_eval_augmentation
from val import _get_model_output_channels, _resolve_model_name, _prepare_pred_mask

SW = Path('/data/project/2026summer/kds0206/cycles/260930_전체보강/sweep')
SW1 = Path('/data/project/2026summer/kds0206/cycles/260929_정보과학회_손실함수/sweep')   # 복숭아 논문 10종 시드 3407·2 는 스윕 1 결과(포도 스윕 1 은 짧은 예산이라 제외 → 스윕 2 먼저 찾음)
SRC = Path('/data/project/2026summer/kds0206/cycles/261006_논문2차수정')
HERE = Path(__file__).resolve().parent
OUT = HERE / 'analysis'
FRUITS = [('blueberry', '블루베리'), ('peach', '복숭아'), ('grape', '포도')]
MODEL, SEED = 'ccaseg_uniformer_s', 3407          # 모델 A, 모든 과실에 공통인 시드
COL_W_IN, FONT = 3.46, 8.0

for f in font_manager.findSystemFonts():
    if 'NotoSansCJK-Regular' in f:
        font_manager.fontManager.addfont(f)
plt.rcParams['font.family'] = 'Noto Sans CJK JP'

picks = json.load(open(SRC / 'fig_dataset_examples.json', encoding='utf-8'))
tops = {r['fruit']: r for r in csv.DictReader(open(OUT / 'table_fruit_top.csv', encoding='utf-8-sig'))}
device = torch.device('cuda')


def predict(run, img_name):
    if run.startswith('grape_'):
        base, run = HERE, run + '_f1'
    else:
        base = SW if (SW / 'runs' / run / 'test_metrics.json').exists() else SW1
    cfg = yaml.safe_load(open(base / 'configs' / f'{run}.yaml', encoding='utf-8'))
    m, d = cfg['MODEL'], cfg['DATASET']
    tf = get_eval_augmentation(cfg['EVAL']['IMAGE_SIZE'], seg_fill=d['IGNORE_LABEL'], use_crop=bool(cfg['EVAL'].get('CROP', False)))
    ds = eval(d['NAME'])(d['ROOT'], 'test', tf)
    idx = [p.stem for p in ds.files].index(img_name)
    image, label = ds[idx]
    model = eval(_resolve_model_name(m['NAME']))(m['BACKBONE'], _get_model_output_channels(ds, cfg['LOSS']))
    ckpt = Path(cfg['SAVE_DIR']) / f"{m['NAME']}_{m['BACKBONE'].replace('/', '_')}_{d['NAME']}_best.pth"
    model.load_state_dict(torch.load(str(ckpt), map_location='cpu'))
    model = model.to(device).eval()
    with torch.no_grad():
        logits = model(image.unsqueeze(0).to(device))
        if logits.shape[-2:] != label.shape[-2:]:
            logits = F.interpolate(logits, size=label.shape[-2:], mode='bilinear', align_corners=False)
        pred = _prepare_pred_mask(logits, cfg['LOSS'])[0].cpu().numpy()
    lab = label.numpy()
    valid = lab != d['IGNORE_LABEL']
    del model; torch.cuda.empty_cache()
    return pred, lab, valid


ZOOM = 0.6   # 확대 창 크기(원본 대비 가로·세로 비율)
crop = {}
rows = {}   # (fruit, kind) -> (overlay, title)
meta = {}
for key, ko in FRUITS:
    name = Path(picks[key]['image']).stem
    t = tops[ko]
    choices = [('single', t['best_single']), ('top1', t['top1'])]
    for kind, loss in choices:
        run = f'{key}_{MODEL}_Bin{loss}_s{SEED}'
        pred, lab, valid = predict(run, name)
        ys, xs = np.where(valid)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        pred, lab = pred[y0:y1, x0:x1], lab[y0:y1, x0:x1]
        img = np.array(Image.open(picks[key]['image']).convert('RGB').resize((x1 - x0, y1 - y0), Image.BILINEAR)).astype(float)
        # 확대: 정답 과실이 가장 많은 영역(가로·세로 ZOOM 비율 창)을 골라 오류가 보이게 한다. 같은 과실의 두 손실은 같은 창을 쓴다
        if key not in crop:
            H, W = lab.shape; h, w = int(H * ZOOM), int(W * ZOOM)   # 원고(10-11)에 들어간 정사각형 창 판과 같은 크기
            ii = np.pad(np.cumsum(np.cumsum(lab == 1, 0), 1), ((1, 0), (1, 0)))
            best, by, bx = -1, 0, 0
            for yy in range(0, H - h + 1, max(1, H // 40)):
                for xx in range(0, W - w + 1, max(1, W // 40)):
                    s_ = ii[yy + h, xx + w] - ii[yy, xx + w] - ii[yy + h, xx] + ii[yy, xx]
                    if s_ > best:
                        best, by, bx = s_, yy, xx
            crop[key] = (by, bx, h, w)
        by, bx, h, w = crop[key]
        tp, fp, fn = (pred == 1) & (lab == 1), (pred == 1) & (lab == 0), (pred == 0) & (lab == 1)
        over = img * 0.55
        for msk, col in ((tp, (40, 170, 60)), (fp, (230, 40, 40)), (fn, (40, 90, 240))):
            over[msk] = img[msk] * 0.35 + np.array(col) * 0.65
        dice = 2 * tp.sum() / max(1, 2 * tp.sum() + fp.sum() + fn.sum())   # 영상 전체 기준
        rows[(key, kind)] = (over[by:by + h, bx:bx + w].astype(np.uint8), f'{loss}\n{dice:.3f}')
        meta[f'{key}_{kind}'] = dict(run=run, image=name, loss=loss, image_dice=float(dice),
                                     tp=int(tp.sum()), fp=int(fp.sum()), fn=int(fn.sum()))
        print(key, kind, loss, round(float(dice), 4), flush=True)

ratios = [rows[(k, 'single')][0].shape[1] / rows[(k, 'single')][0].shape[0] for k, _ in FRUITS]
# 칸 위치를 인치로 직접 계산(gridspec 자동 배치는 가로세로비 때문에 오른쪽 열이 잘렸음)
LEFT_IN, GAP_IN, TOP_IN, LAB_IN, ROWGAP_IN = 0.20, 0.04, 0.17, 0.27, 0.04
avail = COL_W_IN - LEFT_IN - GAP_IN * 2 - 0.03   # 오른쪽 끝 여백
hp = avail / sum(ratios)                       # 한 칸 높이(인치)
fig_h = TOP_IN + 2 * (hp + LAB_IN) + ROWGAP_IN
fig = plt.figure(figsize=(COL_W_IN, fig_h))
for i, kind in enumerate(['single', 'top1']):
    y_top = fig_h - TOP_IN - i * (hp + LAB_IN + ROWGAP_IN)
    x = LEFT_IN
    for j, (key, ko) in enumerate(FRUITS):
        wp = ratios[j] * hp
        ax = fig.add_axes([x / COL_W_IN, (y_top - hp) / fig_h, wp / COL_W_IN, hp / fig_h])
        ov, title = rows[(key, kind)]
        ax.imshow(ov, aspect='auto'); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xlabel(title, fontsize=FONT - 0.5, labelpad=1.0, linespacing=1.0)
        if i == 0:
            ax.set_title(ko, fontsize=FONT + 0.5, pad=2)
        if j == 0:
            ax.set_ylabel('단일 4종 1위' if kind == 'single' else '10종 1위', fontsize=FONT, labelpad=2)   # 손실은 표 2 의 과실별 평균으로 선정(Astra r6)
        x += wp + GAP_IN
fig.savefig(OUT / 'fig_pred_examples.png', dpi=400)
json.dump(meta, open(OUT / 'fig_pred_examples.json', 'w'), ensure_ascii=False, indent=1)
w, h = Image.open(OUT / 'fig_pred_examples.png').size
print('saved', w, h, round(w / 400, 2), round(h / 400, 2))
