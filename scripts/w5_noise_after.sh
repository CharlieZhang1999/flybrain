#!/usr/bin/env bash
# W5 T13: run by scripts/w5_noise_driver.sh after the simulation queue is done (no idle gap):
# Part B decoders at sigma* (if any), then the report. Decoders are resumable (row files are skipped).
cd "$(dirname "$0")/.." || exit 1
LOG=results/w5/noise/run_log.txt
if python -c "import json,sys; sys.exit(0 if json.load(open('results/w5/noise/sigma_star.json'))['sigma_star_mv'] is not None else 1)"; then
  echo "$(date '+%F %T') [after] decoders start" >> "$LOG"
  python scripts/w5_noise_decode.py --threads 4 > results/w5/noise/decode_stdout.txt 2>&1
  echo "$(date '+%F %T') [after] decoders exit $?" >> "$LOG"
fi
python scripts/w5_noise_report.py > results/w5/noise/report_stdout.txt 2>&1
echo "$(date '+%F %T') [after] report exit $?" >> "$LOG"
