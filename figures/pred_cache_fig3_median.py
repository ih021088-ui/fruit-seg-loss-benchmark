# 261024 중앙값 예시판(pred_cache_fig3_parts.py 복사본): 과실마다 per_image_dice.csv 에서 결합-IoU Dice 차이가 중앙값에 가장 가까운 시험 이미지를 골라 cache_fig3_median.* 에 저장.
# 261024 그림 3 구성 손실 대 결합 손실판(pred_cache_fig3.py 복사본): 위 줄을 단일 1위 대신 IoU(전체 1위 결합 손실의 영역 기반 구성 손실)로 바꾸고 cache_fig3_parts.* 에 저장.
# 261024 100에폭 450런 실측판(261020_그림수정/pred_cache_fig3.py 복사본): 손실 선정은 analysis_100ep/table_fruit_top.csv, 블루베리·포도 가중치는 261020_5fold_100ep 의 _f1 런, 복숭아는 그대로.
# 261020 그림 3 다시 그리기: 5fold_sweep/pred_examples_5fold.py 의 예측 부분만 복사해 CPU로 돌리고 겹침 이미지를 cache_fig3.npz 에 저장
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
HERE = Path('/data/project/2026summer/platform/work/choi_inhun/정보과학회/5fold_sweep')
OUT = HERE / 'analysis'
FRUITS = [('blueberry', '블루베리'), ('peach', '복숭아'), ('grape', '포도')]
MODEL, SEED = 'ccaseg_uniformer_s', 3407          # 모델 A, 모든 과실에 공통인 시드
COL_W_IN, FONT = 3.46, 8.0

for f in font_manager.findSystemFonts():
    if 'NotoSansCJK-Regular' in f:
        font_manager.fontManager.addfont(f)
plt.rcParams['font.family'] = 'Noto Sans CJK JP'

picks = json.load(open(SRC / 'fig_dataset_examples.json', encoding='utf-8'))
tops = {r['fruit']: r for r in csv.DictReader(open(Path('/data/project/2026summer/platform/work/choi_inhun/정보과학회/261020_5fold_100ep/analysis_100ep/table_fruit_top.csv'), encoding='utf-8-sig'))}
device = torch.device('cpu')
import statistics
_R = list(csv.DictReader(open(Path(__file__).resolve().parent / 'per_image_dice.csv', encoding='utf-8')))
for _k in ('blueberry', 'peach', 'grape'):
    _rs = [r for r in _R if r['fruit'] == _k]
    _med = statistics.median(float(r['diff']) for r in _rs)
    _p = min(_rs, key=lambda r: abs(float(r['diff']) - _med))
    picks[_k] = dict(image=_p['image'])
    print('pick', _k, Path(_p['image']).name, 'median', round(_med, 4), 'diff', round(float(_p['diff']), 4), flush=True)   # 261020: 그림 다시 그리기용, GPU 안 씀


def predict(run, img_name):
    if run.startswith(('grape_', 'blueberry_')):
        base, run = HERE.parent / '261020_5fold_100ep', run + '_f1'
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
    del model; pass
    return pred, lab, valid


ZOOM = 0.6   # 확대 창 크기(원본 대비 가로·세로 비율)
crop = {}
rows = {}   # (fruit, kind) -> (overlay, title)
meta = {}
for key, ko in FRUITS:
    name = Path(picks[key]['image']).stem
    t = tops[ko]
    assert t['top1'].startswith('IoU'), t['top1']
    choices = [('single', 'IoU'), ('top1', t['top1'])]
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


np.savez_compressed(Path(__file__).resolve().parent / 'cache_fig3_median.npz', **{f'{k}__{kind}': v[0] for (k, kind), v in rows.items()})
json.dump({f'{k}__{kind}': v[1] for (k, kind), v in rows.items()}, open(Path(__file__).resolve().parent / 'cache_fig3_median_titles.json', 'w'), ensure_ascii=False, indent=1)
print('cached')
