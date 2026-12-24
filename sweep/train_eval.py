# 한 런의 학습(tools/train.py)과 시험 평가(eval_test.py)를 한 파이썬 프로세스에서 이어 돌려 torch 시작 지연을 한 번만 겪게 하는 래퍼 (K01)
import runpy
import sys
from pathlib import Path

REPO = '/data/project/2026summer/kds0206/semantic-segmentation'
HERE = Path(__file__).resolve().parent

cfg = sys.argv[sys.argv.index('--cfg') + 1]
sys.argv = [REPO + '/tools/train.py', '--cfg', cfg]
runpy.run_path(REPO + '/tools/train.py', run_name='__main__')
print('=== TRAIN_DONE — 시험 평가 시작', flush=True)

sys.path.insert(0, str(HERE))
import eval_test  # noqa: E402

eval_test.main(cfg, 'test')
