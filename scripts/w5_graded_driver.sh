#!/usr/bin/env bash
# W5 T14: chains `w5_graded.py queue` calls (110 min each) until the queue is done (exit 0) or stops
# (3 unstable at alpha 0.9, 6 > 10 min per episode). After exit 0: decoders (resumable), then the report.
# Start detached:
#   setsid nohup bash scripts/w5_graded_driver.sh > results/w5/graded/driver.out 2>&1 &
# One heavy process at a time: refuses to start if another queue or decoder run is active.
cd "$(dirname "$0")/.." || exit 1
LOG=results/w5/graded/run_log.txt
mkdir -p results/w5/graded
if pgrep -f "w5_graded.py (queue|pilot_b|run)|w5_graded_decode.py|w5_noise.py queue|w5_gain_sweep.py queue" > /dev/null; then
  echo "$(date '+%F %T') [driver] another run is active; not started" >> "$LOG"; exit 1
fi
echo "$(date '+%F %T') [driver] start (pid $$)" >> "$LOG"
while true; do
  python scripts/w5_graded.py queue --max-min 110
  rc=$?
  echo "$(date '+%F %T') [driver] queue exit $rc" >> "$LOG"
  [ "$rc" -eq 2 ] && continue
  break
done
if [ "$rc" -eq 0 ]; then
  echo "$(date '+%F %T') [driver] decoders start" >> "$LOG"
  python scripts/w5_graded_decode.py --threads 4 >> results/w5/graded/decode_stdout.txt 2>&1
  echo "$(date '+%F %T') [driver] decoders exit $?" >> "$LOG"
  python scripts/w5_graded_report.py all > results/w5/graded/report_stdout.txt 2>&1
  echo "$(date '+%F %T') [driver] report exit $?" >> "$LOG"
fi
echo "$(date '+%F %T') [driver] end" >> "$LOG"
