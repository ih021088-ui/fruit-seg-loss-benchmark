# 261020 100에폭 재실험 러너 — 5fold_sweep/run_5fold_sweep.sh 복사본(S 경로만 바꿈)
# 손실 비교 5겹 스윕 러너 (곽동신 260930_전체보강/sweep/run_sweep.sh 의 큐·워커 방식을 그대로 가져옴).
# queue.txt 의 런을 GPU 한 장에 하나씩 돌린다. 끝난 런(test_metrics.json 있음)은 건너뛰므로 다시 실행하면 이어서 돈다.
# 사용: nohup bash run_sweep.sh 0 1 2 3 4 5 6 7 > run_sweep.nohup 2>&1 &
S=/data/project/2026summer/platform/work/choi_inhun/정보과학회/261020_5fold_100ep
REPO=/data/project/2026summer/kds0206/semantic-segmentation
PY=/home/cih0210/miniconda3/envs/kwak/bin/python
GPUS=("$@"); [ ${#GPUS[@]} -eq 0 ] && { echo "GPU 번호를 인자로 주세요"; exit 1; }
cd $REPO; export PYTHONPATH=$REPO
touch $S/failed.txt

log() { echo "$(date '+%F %T') $*" >> $S/sweep.log; }

# 다음 런 하나를 잠금 안에서 꺼낸다(끝난 런은 건너뜀). 없으면 빈 줄.
next_job() {
  exec 9>$S/queue.lock; flock 9
  local pos=$(cat $S/queue.pos) total=$(wc -l < $S/queue.txt) r=""
  while [ $pos -lt $total ]; do
    pos=$((pos+1)); r=$(sed -n "${pos}p" $S/queue.txt)
    [ -f $S/runs/$r/test_metrics.json ] && { r=""; continue; }
    break
  done
  echo $pos > $S/queue.pos; flock -u 9; echo "$r"
}

run_once() {  # $1 gpu, $2 run
  local g=$1 r=$2 C=$S/configs/$2.yaml D=$S/runs/$2
  mkdir -p $D
  echo "start $(date '+%F %T') gpu $g" >> $D/time.txt
  # taskset 16-79: CPU 0~15 는 늘 100% 라 torch 시작이 멈추는 일이 있었다(원본 러너 주석)
  CUDA_VISIBLE_DEVICES=$g taskset -c 16-79 $PY $S/train_eval.py --cfg $C > $D/train.log 2>&1
  local rc=$?; echo "train_eval_rc $rc $(date '+%F %T')" >> $D/time.txt
  [ $rc -eq 0 ] && [ -f $D/test_metrics.json ]
}

status() {
  local g done=$(ls $S/runs/*/test_metrics.json 2>/dev/null | wc -l)
  { echo "갱신 $(date '+%F %T') · 끝난 런 $done / 큐 $(wc -l < $S/queue.txt) · 실패 $(grep -c . $S/failed.txt)"
    for g in ${GPUS[@]}; do echo "GPU $g: $(cat $S/.gpu$g 2>/dev/null)"; done; } > $S/status.txt
}

worker() {  # $1 gpu
  local g=$1
  while true; do
    [ -f $S/STOP ] && { log "gpu$g STOP 파일 — 새 런 안 함"; break; }
    # 남(다른 사용자)이 이 GPU 를 쓰고 있으면 비워질 때까지 기다린다
    local used=$(nvidia-smi -i $g --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
    if [ "$used" -gt 1500 ]; then echo "대기(다른 프로세스 ${used}MiB)" > $S/.gpu$g; status; sleep 60; continue; fi
    local r=$(next_job)
    [ -z "$r" ] && { log "gpu$g 큐 끝"; break; }
    echo "$r (시작 $(date '+%T'))" > $S/.gpu$g; status; log "gpu$g 시작 $r"
    if run_once $g $r; then log "gpu$g 끝 $r"
    else
      log "gpu$g 실패 $r — 한 번 재시도"
      if run_once $g $r; then log "gpu$g 재시도 성공 $r"
      else echo "$r $(date '+%F %T') gpu$g" >> $S/failed.txt; log "gpu$g 재시도 실패 $r"; fi
    fi
    echo "쉼" > $S/.gpu$g; status
  done
  echo "종료" > $S/.gpu$g; status
}

log "스윕 시작 (pid $$, GPU ${GPUS[*]})"
for g in ${GPUS[@]}; do worker $g & sleep 20; done
wait
status
echo "끝 $(date '+%F %T') · $(head -1 $S/status.txt)" > $S/DONE
log "스윕 끝 — DONE 작성"
