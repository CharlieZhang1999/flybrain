#!/bin/bash
# W7 T17 driver (decoders): resumable, logs to results/w7/ladder/run_log.txt.
# Usage: nohup bash scripts/w7_ladder_driver.sh <jobs> <workers> > /dev/null 2>&1 &
cd "$(dirname "$0")/.." || exit 1
export PYTHONPATH=.
LOG=results/w7/ladder/run_log.txt
mkdir -p results/w7/ladder
for try in 1 2 3; do
  python scripts/w7_ladder.py run --jobs "$1" --workers "${2:-4}" --threads 1 >> results/w7/ladder/stdout.txt 2>&1 && break
  echo "$(date '+%F %T') driver: $1 exited with $? (try $try)" >> "$LOG"
done
echo "$(date '+%F %T') driver: $1 FINISHED" >> "$LOG"
