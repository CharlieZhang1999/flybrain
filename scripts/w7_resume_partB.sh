#!/bin/bash
# W7 T17: resume Part B after a container restart (finished units are skipped), then the summary.
cd "$(dirname "$0")/.." || exit 1
LOG=results/w7/ladder/run_log.txt
echo "$(date '+%F %T') resume: Part B restarted after a container restart" >> $LOG
bash scripts/w7_ladder_driver.sh partB 4
python scripts/w7_ladder.py summary >> results/w7/ladder/stdout_summary.txt 2>&1
echo "$(date '+%F %T') chain: ALL DONE" >> $LOG
