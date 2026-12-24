# 학습이 끝난 런의 best 체크포인트로 시험 분할을 평가해 test_metrics.json 을 남기는 스크립트 (E01)
import argparse
import json
import sys
import time
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

REPO = '/data/project/2026summer/kds0206/semantic-segmentation'
sys.path.insert(0, REPO)
sys.path.insert(0, REPO + '/tools')
from semseg.models import *  # noqa: F401,F403
from semseg.datasets import *  # noqa: F401,F403
from semseg.augmentations import get_eval_augmentation
from val import evaluate, _get_model_output_channels, _resolve_model_name


def main(cfg_path, split):
    cfg = yaml.safe_load(open(cfg_path, encoding='utf-8'))
    save_dir = Path(cfg['SAVE_DIR'])
    m, d = cfg['MODEL'], cfg['DATASET']
    ckpt = save_dir / f"{m['NAME']}_{m['BACKBONE'].replace('/', '_')}_{d['NAME']}_best.pth"
    tf = get_eval_augmentation(cfg['EVAL']['IMAGE_SIZE'], seg_fill=d['IGNORE_LABEL'],
                               use_crop=bool(cfg['EVAL'].get('CROP', False)))
    ds = eval(d['NAME'])(d['ROOT'], split, tf)
    dl = DataLoader(ds, 1, num_workers=2, pin_memory=True)
    model = eval(_resolve_model_name(m['NAME']))(m['BACKBONE'], _get_model_output_channels(ds, cfg['LOSS']))
    model.load_state_dict(torch.load(str(ckpt), map_location='cpu'))
    device = torch.device('cuda')
    model = model.to(device)
    t0 = time.time()
    with torch.no_grad():
        acc, macc, f1, mf1, ious, miou, prec, mprec, rec, mrec = evaluate(model, dl, device, cfg['LOSS'])
    out = {
        'run': save_dir.name, 'split': split, 'n_images': len(ds), 'checkpoint': str(ckpt),
        'fg_IoU': float(ious[1]), 'fg_Dice': float(f1[1]),
        'fg_Precision': float(prec[1]), 'fg_Recall': float(rec[1]),
        'mIoU': float(miou), 'pixel_acc': float(acc), 'eval_seconds': round(time.time() - t0, 1),
        'eval_image_size': cfg['EVAL']['IMAGE_SIZE'],
    }
    (save_dir / f'{split}_metrics.json').write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, ensure_ascii=False))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--cfg', required=True)
    ap.add_argument('--split', default='test', choices=['val', 'test'])
    a = ap.parse_args()
    main(a.cfg, a.split)
