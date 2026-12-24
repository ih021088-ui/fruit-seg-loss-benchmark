# 261024 그림 3 예시 고르기: 모델 A, 겹 1에서 IoU 와 과실별 1위 결합 손실의 시험 이미지별 Dice(패딩 제외 화소)를 per_image_dice.csv 에 저장. 예측 코드는 pred_cache_fig3.py 와 같음.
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
device = torch.device('cuda')


def load(run):
    if run.startswith(('grape_', 'blueberry_')):
        base, run = HERE.parent / '261020_5fold_100ep', run + '_f1'
    else:
        base = SW if (SW / 'runs' / run / 'test_metrics.json').exists() else SW1
    cfg = yaml.safe_load(open(base / 'configs' / f'{run}.yaml', encoding='utf-8'))
    m, d = cfg['MODEL'], cfg['DATASET']
    tf = get_eval_augmentation(cfg['EVAL']['IMAGE_SIZE'], seg_fill=d['IGNORE_LABEL'], use_crop=bool(cfg['EVAL'].get('CROP', False)))
    ds = eval(d['NAME'])(d['ROOT'], 'test', tf)
    model = eval(_resolve_model_name(m['NAME']))(m['BACKBONE'], _get_model_output_channels(ds, cfg['LOSS']))
    ckpt = Path(cfg['SAVE_DIR']) / f"{m['NAME']}_{m['BACKBONE'].replace('/', '_')}_{d['NAME']}_best.pth"
    model.load_state_dict(torch.load(str(ckpt), map_location='cpu'))
    return model.to(device).eval(), ds, cfg, d['IGNORE_LABEL']


rows = []
for key, ko in FRUITS:
    loss_b = tops[ko]['top1']
    res = {}
    for loss in ('IoU', loss_b):
        run = f'{key}_{MODEL}_Bin{loss}_s{SEED}'
        model, ds, cfg, ign = load(run)
        with torch.no_grad():
            for i in range(len(ds)):
                image, label = ds[i]
                logits = model(image.unsqueeze(0).to(device))
                if logits.shape[-2:] != label.shape[-2:]:
                    logits = F.interpolate(logits, size=label.shape[-2:], mode='bilinear', align_corners=False)
                pred = _prepare_pred_mask(logits, cfg['LOSS'])[0].cpu().numpy()
                lab = label.numpy(); v = lab != ign
                tp = ((pred == 1) & (lab == 1) & v).sum(); fp = ((pred == 1) & (lab == 0) & v).sum(); fn = ((pred == 0) & (lab == 1) & v).sum()
                res.setdefault(ds.files[i], {})[loss] = 2 * tp / max(1, 2 * tp + fp + fn)
        print(key, loss, len(ds), flush=True)
        del model; torch.cuda.empty_cache()
    for f, r in res.items():
        rows.append(dict(fruit=key, image=str(f), part='IoU', combo=loss_b, dice_part=r['IoU'], dice_combo=r[loss_b], diff=r[loss_b] - r['IoU']))
with open(Path(__file__).resolve().parent / 'per_image_dice.csv', 'w', newline='', encoding='utf-8') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print('done', len(rows))
