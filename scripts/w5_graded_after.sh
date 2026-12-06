#!/usr/bin/env bash
# W5 T14: decoders (resumable: finished rows and cached folds are skipped), H3's track first
# (no_hop1, then full, then no_direct), then the report. Run detached after the episode queue:
#   setsid nohup bash scripts/w5_graded_after.sh > results/w5/graded/after.out 2>&1 &
cd "$(dirname "$0")/.." || exit 1
LOG=results/w5/graded/run_log.txt
if pgrep -f "w5_graded.py (queue|pilot_b|run)|w5_graded_decode.py" > /dev/null; then
  echo "$(date '+%F %T') [after] another run is active; not started" >> "$LOG"; exit 1
fi
for tr in no_hop1 full no_direct; do
  echo "$(date '+%F %T') [after] decoders track $tr start" >> "$LOG"
  python scripts/w5_graded_decode.py --tracks "$tr" --threads 4 >> results/w5/graded/decode_stdout.txt 2>&1
  rc=$?
  echo "$(date '+%F %T') [after] decoders track $tr exit $rc" >> "$LOG"
  [ "$rc" -ne 0 ] && exit "$rc"
done
python scripts/w5_graded_report.py all > results/w5/graded/report_stdout.txt 2>&1
rc=$?
echo "$(date '+%F %T') [after] report exit $rc" >> "$LOG"
