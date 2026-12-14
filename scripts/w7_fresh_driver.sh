#!/bin/bash
# W7 T17 Part A: simulate the 120 fresh episodes (calib and shuffle in parallel, 2 torch threads each),
# then rebuild index.csv and write the fresh checksum file. Resumable: finished episodes are skipped.
# Usage: nohup bash scripts/w7_fresh_driver.sh > /dev/null 2>&1 &
cd "$(dirname "$0")/.."
LOG=results/w7/ladder/run_log.txt
mkdir -p results/w7/ladder results/w7/fresh
ts() { date '+%Y-%m-%d %H:%M:%S'; }
echo "$(ts) [partA-sim] start (pid $$)" >> $LOG
sim() {
  for try in 1 2 3; do
    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python scripts/w5_hidden_state.py run 0 120 $1 --profile fresh \
      >> results/w7/fresh/sim_$1.out 2>&1 && return 0
    echo "$(ts) [partA-sim] $1 exited with $? (try $try)" >> $LOG
  done
  return 1
}
T0=$(date +%s)
sim calib & P1=$!
sim shuffle & P2=$!
wait $P1; R1=$?
wait $P2; R2=$?
python scripts/w5_hidden_state.py index --profile fresh >> $LOG 2>&1
( cd results/w7/fresh && find activity labels -type f -name '*.npz' | sort | xargs md5sum > FRESH_dataset_md5.txt \
  && md5sum specs.json labels/segments.json labels/index.csv >> FRESH_dataset_md5.txt )
echo "$(ts) [partA-sim] wall $(( $(date +%s) - T0 )) s, calib rc $R1, shuffle rc $R2" >> $LOG
if [ $R1 -eq 0 ] && [ $R2 -eq 0 ]; then echo "$(ts) [partA-sim] DONE" >> $LOG; else echo "$(ts) [partA-sim] ERROR" >> $LOG; fi
