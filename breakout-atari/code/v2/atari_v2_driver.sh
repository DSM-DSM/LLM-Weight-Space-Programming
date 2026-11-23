#!/bin/bash
# v2 全流程驱动器：等 w128 续跑收尾 → 四档 50 轮 → 八份 1,000 局评测 → 汇总
# 纪律：绝不 kill 任何在跑的进程；只等它们自己收尾
set -u
cd /data2/atari_work/v2
mkdir -p out
CLASSES='4,4;6,4;4,6;5,5;5,4;4,5;5,6;6,5;6,6'
DRV=/data2/atari_work/v2/out/driver.log
log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$DRV"; }

log "驱动器启动；当前 load: $(cat /proc/loadavg)"

# ---- 1) 等 w32/w128 的续跑收尾（有它们的进程就等；不 kill）
i=0
while [ $i -lt 720 ]; do
  n=$(ps -eo cmd | grep -c '[a]tari_A_round_d2.py\|[a]tari_A_round_p2p.py')
  if [ "$n" -eq 0 ]; then break; fi
  sleep 20
  i=$((i+1))
done
log "A 路续跑已收尾，等了 $((i*20)) 秒；load: $(cat /proc/loadavg)"

# ---- 2) 四档各 50 轮（每档 5 个 worker，四档并行 = 20 进程 / 24 核）
for H in 32 64 96 128; do
  nohup env PYTHONPATH=/data2/atari_work/code /data2/envs/atari/bin/python atari_v2_round.py \
    --width "$H" --rounds 50 --episodes 200 --sticky 0.1 --workers 5 \
    --outdir /data2/atari_work/v2/out --classes "$CLASSES" \
    > "/data2/atari_work/v2/out/round_w${H}.log" 2>&1 &
  log "launched w${H} 50 轮 (pid $!)"
  sleep 3
done
wait
log "四档 50 轮全部结束；load: $(cat /proc/loadavg)"
ls -la /data2/atari_work/v2/out/*.npz | tee -a "$DRV"

# ---- 3) 八份 1,000 局最终评测（未改动的 atari_eval.py + --encoder 指向 v2）
bash /data2/atari_work/v2/atari_v2_final_eval.sh > /data2/atari_work/v2/out/final_eval.log 2>&1
log "八份评测结束；load: $(cat /proc/loadavg)"
tail -16 /data2/atari_work/v2/out/final_eval.log | tee -a "$DRV"

# ---- 4) 汇总
PYTHONPATH=/data2/atari_work/code /data2/envs/atari/bin/python /data2/atari_work/v2/atari_v2_summary.py \
  > /data2/atari_work/v2/out/summary_gen.log 2>&1 \
  && log "汇总已生成 atari_v2_summary.md" || log "SUMMARY_FAILED 见 out/summary_gen.log"

log "ALL DONE"
touch /data2/atari_work/v2/out/DRIVER_DONE
