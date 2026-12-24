# 심사의견(학습시간 영향) 근거: 100에폭 5겹 450런의 에폭당 학습 시간과 조기 종료 에폭을 손실별로 집계한다.
# epoch_seconds 는 tools/train.py 의 학습 루프(순전파·손실·역전파·갱신)만 잰 값이며 검증 평가는 빠져 있다.
# 첫 에폭(데이터 로더·cudnn 준비)은 빼고 런별 중앙값을 쓰고, 같은 과실·모델·겹 평균으로 나눈 상대값으로 비교한다.
import glob, os, re
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
SINGLE = ['IoU', 'Dice', 'BCE', 'Focal']

runs = glob.glob(f'{BASE}/261020_5fold_100ep/runs/*') + glob.glob(f'{BASE}/5fold_sweep/runs/peach*')
old = pd.read_csv(f'{BASE}/5fold_sweep/analysis/runs_all.csv', encoding='utf-8-sig')
runs += list(old[(old.fruit == 'peach') & (old.fold == 1)].run)  # 복숭아 겹 1은 기존 시드 3407 런

rows = []
for d in runs:
    h = pd.read_csv(os.path.join(d, 'training_history.csv'), encoding='utf-8-sig')
    m = re.match(r'(\w+?)_(.+)_Bin(\w+?)_s3407(?:_f(\d))?$', os.path.basename(d.rstrip('/')))
    rows.append(dict(fruit=m[1], model=m[2], loss=m[3], fold=int(m[4] or 1),
                     epoch_sec=h.epoch_seconds.iloc[1:].median(), epochs=len(h)))
df = pd.DataFrame(rows)
assert len(df) == 450, len(df)
df['rel'] = df.epoch_sec / df.groupby(['fruit', 'model', 'fold']).epoch_sec.transform('mean')

g = df.groupby('loss').agg(rel_median=('rel', 'median'), rel_q1=('rel', lambda s: s.quantile(.25)),
                           rel_q3=('rel', lambda s: s.quantile(.75)), epoch_sec_median=('epoch_sec', 'median'),
                           epochs_mean=('epochs', 'mean'))
g['group'] = ['단일' if l in SINGLE else '복합' for l in g.index]
g = g.sort_values('rel_median')
g.to_csv(f'{HERE}/train_time_by_loss.csv', encoding='utf-8-sig', float_format='%.4f')
df.to_csv(f'{HERE}/train_time_runs.csv', index=False, encoding='utf-8-sig', float_format='%.4f')
print(g.round(3))
print('손실별 상대 시간 중앙값 범위(%):', round((g.rel_median.max() - g.rel_median.min()) * 100, 2))
print('단일/복합 상대 시간 중앙값:', df.groupby(df.loss.isin(SINGLE).map({True: '단일', False: '복합'})).rel.median().round(4).to_dict())
