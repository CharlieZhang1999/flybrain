#!/bin/bash
# W7 T17 chain: wait for the fresh simulation, then Part A decoders, then Part B (4 workers each).
cd "$(dirname "$0")/.." || exit 1
LOG=results/w7/ladder/run_log.txt
until grep -q "\[partA-sim\] \(DONE\|ERROR\)" $LOG; do sleep 60; done
grep -q "\[partA-sim\] ERROR" $LOG && { echo "$(date '+%F %T') chain: simulation ERROR, stop" >> $LOG; exit 1; }
bash scripts/w7_ladder_driver.sh partA 4
python scripts/w7_ladder.py summary >> results/w7/ladder/stdout_summary.txt 2>&1
echo "$(date '+%F %T') chain: partA scored" >> $LOG
bash scripts/w7_ladder_driver.sh partB 4
python scripts/w7_ladder.py summary >> results/w7/ladder/stdout_summary.txt 2>&1
echo "$(date '+%F %T') chain: ALL DONE" >> $LOG
