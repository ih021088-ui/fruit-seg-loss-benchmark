# 손실 비교 논문용 5겹 분할(묶음 단위, 겹마다 학습 70 / 검증 10 / 시험 20)을 만든다. 원본 데이터·기존 분할표는 읽기만 한다.
# 겹 1 = 기존 고정 분할 v8_loss_seed3407 그대로(포도는 삭제 대상 692장만 뺌) → 블루베리·복숭아의 기존 시드 3407 런을 겹 1로 쓸 수 있다.
# 방법: 전체를 묶음 단위 10등분(d1~d10)으로 나눈다. d1+d2 = 기존 시험, d3 = 기존 검증, d4~d10 = 기존 학습을 7등분.
#       겹 k 의 시험 = d(2k-1)+d(2k), 검증 = 그다음 등분 d(2k+1) (겹 5는 d1), 학습 = 나머지 7개 등분.
import csv, json, os, random
from collections import defaultdict
from datetime import datetime, timezone

K = '/data/project/2026summer/kds0206'
SRC = f'{K}/protocol_splits_candidate/v8_loss_seed3407'
GRAPE_REMOVE = '/data/project/2026summer/platform/work/choi_inhun/dup_audit_260917/grape_embed_only_261002/261003_grape_전체_삭제번호_692.txt'
OUT = os.path.dirname(os.path.abspath(__file__))
SEED = 3407
FRUITS = ['blueberry', 'peach', 'grape']


def assign(groups, bins):
    """기존 분할 스크립트와 같은 방식: 묶음을 섞은 뒤 큰 것부터, 장수가 가장 모자란 등분에 넣는다."""
    keys = sorted(groups)
    random.Random(SEED).shuffle(keys)
    keys.sort(key=lambda g: -len(groups[g]))
    cnt = {b: 0 for b in bins}
    out = {}
    for g in keys:
        b = min(bins, key=lambda b: cnt[b])
        out[g] = b
        cnt[b] += len(groups[g])
    return out


def fold_split(decile, k):
    if decile in (2 * k - 1, 2 * k):
        return 'test'
    return 'val' if decile == (2 * k) % 10 + 1 else 'train'


remove = set(open(GRAPE_REMOVE).read().split())
manifest = {'schema_version': 1, 'created_utc': datetime.now(timezone.utc).isoformat(),
            'generator': os.path.abspath(__file__), 'seed': SEED, 'source_split': SRC,
            'grape_removed_list': GRAPE_REMOVE, 'data_root': f'{K}/datasets_merged_260929',
            'rule': '겹 k: 시험 = 등분 2k-1, 2k / 검증 = 등분 (2k mod 10)+1 / 학습 = 나머지. 겹 1 = 기존 고정 분할',
            'datasets': {}}
for f in FRUITS:
    rows = list(csv.DictReader(open(f'{SRC}/{f}.csv')))
    n_src = len(rows)
    if f == 'grape':
        rows = [r for r in rows if r['sample_id'] not in remove]
    by = {s: defaultdict(list) for s in ('train', 'val', 'test')}
    for r in rows:
        by[r['split']][r['group_id']].append(r['sample_id'])
    assert not (set(by['train']) & set(by['val']) or set(by['train']) & set(by['test']) or set(by['val']) & set(by['test']))
    dec = {g: 3 for g in by['val']}
    dec.update(assign(by['test'], [1, 2]))
    dec.update(assign(by['train'], list(range(4, 11))))
    out = []
    for r in sorted(rows, key=lambda r: r['sample_id']):
        d = dec[r['group_id']]
        o = {'sample_id': r['sample_id'], 'image_path': r['image_path'], 'mask_path': r['mask_path'],
             'group_id': r['group_id'], 'group_source': r['group_source'], 'decile': d}
        o.update({f'fold{k}': fold_split(d, k) for k in range(1, 6)})
        out.append(o)
    # 검증: 겹 1 = 기존 분할, 모든 영상이 시험에 정확히 1번·검증에 정확히 1번(등분 홀수만), 묶음이 겹 안에서 안 갈림
    for r, o in zip(sorted(rows, key=lambda r: r['sample_id']), out):
        assert o['fold1'] == r['split'], (f, o['sample_id'])
        assert sum(o[f'fold{k}'] == 'test' for k in range(1, 6)) == 1
    for k in range(1, 6):
        gs = defaultdict(set)
        for o in out:
            gs[o['group_id']].add(o[f'fold{k}'])
        assert all(len(v) == 1 for v in gs.values())
    with open(f'{OUT}/{f}.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    cnt = lambda k: {s: sum(o[f'fold{k}'] == s for o in out) for s in ('train', 'val', 'test')}
    manifest['datasets'][f] = {
        'total': len(out), 'source_total': n_src, 'groups': len(dec),
        'images_per_decile': {d: sum(o['decile'] == d for o in out) for d in range(1, 11)},
        'images_per_fold': {f'fold{k}': cnt(k) for k in range(1, 6)},
        'groups_per_fold_test': {f'fold{k}': len({o['group_id'] for o in out if o[f'fold{k}'] == 'test'}) for k in range(1, 6)}}
json.dump(manifest, open(f'{OUT}/manifest.json', 'w'), ensure_ascii=False, indent=1)
for f, m in manifest['datasets'].items():
    print(f, m['total'], '장', m['groups'], '묶음')
    for k, c in m['images_per_fold'].items():
        print('  ', k, f"학습 {c['train']} / 검증 {c['val']} / 시험 {c['test']}", f"({c['train']/m['total']:.3f}/{c['val']/m['total']:.3f}/{c['test']/m['total']:.3f})")
