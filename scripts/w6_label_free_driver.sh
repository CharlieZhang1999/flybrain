#!/bin/bash
# W6 T15 driver: one process per method (so maxrss is per method), resumable (finished units are skipped).
# Usage: nohup bash scripts/w6_label_free_driver.sh > /dev/null 2>&1 &
cd "$(dirname "$0")/.." || exit 1
LOG=results/w6/label_free/run_log.txt
for m in m1_pca m2_cebra m3_vae; do
  python scripts/w6_label_free.py run --methods "$m" --threads 4 >> results/w6/label_free/stdout_$m.txt 2>&1 \
    || echo "$(date '+%F %T') driver: $m exited with $?" >> "$LOG"
done
python scripts/w6_label_free.py summary >> results/w6/label_free/stdout_summary.txt 2>&1
echo "$(date '+%F %T') driver: ALL DONE" >> "$LOG"
