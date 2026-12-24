# 5겹 스윕 준비: ① 겹별 데이터 폴더(원본으로 가는 심볼릭 링크) ② 런 설정 yaml ③ 대기열. 원본 데이터·기존 설정은 읽기만 한다.
# 설정은 논문에 쓴 기존 시드 3407 yaml(260930_전체보강/sweep/configs)을 그대로 읽어 DATASET.ROOT 와 SAVE_DIR 두 줄만 바꾼다.
import csv, os
from pathlib import Path
import yaml

K = Path('/data/project/2026summer/kds0206')
SRC_CFG = K / 'cycles/260930_전체보강/sweep/configs'
HERE = Path(__file__).resolve().parent
SPLIT = HERE.parent / '5fold_split'
DATA, CFG, RUNS = HERE / 'data', HERE / 'configs', HERE / 'runs'
FRUITS = ['grape', 'peach', 'blueberry']
MODELS = ['ccaseg_uniformer_s', 'lightham_mit_b2', 'lightham_uniformer_s']
LOSSES = ['BinIoU', 'BinDice', 'BinBCE', 'BinFocal', 'BinIoUDice', 'BinIoUBCE', 'BinIoUFocal', 'BinDiceBCE', 'BinDiceFocal', 'BinBCEFocal']
# 겹 1 은 기존 고정 분할과 같다. 블루베리·복숭아 겹 1 은 기존 시드 3407 런을 그대로 쓰므로 돌리지 않는다(포도는 데이터가 바뀌어 다시 돌림).
SKIP = {('blueberry', 1), ('peach', 1)}

# ① 겹별 폴더
n_link = 0
for f in FRUITS:
    for r in csv.DictReader(open(SPLIT / f'{f}.csv')):
        for k in range(1, 6):
            if (f, k) in SKIP:
                continue
            for kind, col in (('images', 'image_path'), ('masks', 'mask_path')):
                src = K / r[col]
                dst = DATA / f'fold{k}' / f / r[f'fold{k}'] / kind / src.name
                if not dst.is_symlink():
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    os.symlink(src, dst)
                    n_link += 1
# ②③ 설정과 대기열
CFG.mkdir(exist_ok=True)
queue, n_cfg = [], 0
for k in range(1, 6):
    for f in FRUITS:
        if (f, k) in SKIP:
            continue
        for m in MODELS:
            for l in LOSSES:
                base = f'{f}_{m}_{l}_s3407'
                run = f'{base}_f{k}'
                cfg = yaml.safe_load((SRC_CFG / f'{base}.yaml').read_text(encoding='utf-8'))
                cfg['DATASET']['ROOT'] = str(DATA / f'fold{k}' / f)
                cfg['SAVE_DIR'] = str(RUNS / run)
                p = CFG / f'{run}.yaml'
                if not p.exists():
                    p.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding='utf-8')
                    n_cfg += 1
                queue.append(run)
q = HERE / 'queue.txt'
if not q.exists():
    q.write_text('\n'.join(queue) + '\n')
    (HERE / 'queue.pos').write_text('0\n')
print(f'링크 {n_link}개, 새 설정 {n_cfg}개, 대기열 {len(queue)}런')
