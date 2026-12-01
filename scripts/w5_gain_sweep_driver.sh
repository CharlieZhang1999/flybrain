#!/usr/bin/env bash
# W5 T12: chains `w5_gain_sweep.py queue` calls (110 min each) until the queue is done (exit 0)
# or stops (3 runaway, 4 budget, 5 no stable gain > 1.0). Start detached:
#   setsid nohup bash scripts/w5_gain_sweep_driver.sh > results/w5/gain_sweep/driver.out 2>&1 &
# One simulation process at a time: refuses to start if another queue is running.
cd "$(dirname "$0")/.." || exit 1
LOG=results/w5/gain_sweep/run_log.txt
mkdir -p results/w5/gain_sweep
if pgrep -f "w5_gain_sweep.py queue" > /dev/null; then
  echo "$(date '+%F %T') [driver] another queue is running; not started" >> "$LOG"; exit 1
fi
echo "$(date '+%F %T') [driver] start (pid $$)" >> "$LOG"
while true; do
  python scripts/w5_gain_sweep.py queue --max-min 110
  rc=$?
  echo "$(date '+%F %T') [driver] queue exit $rc" >> "$LOG"
  [ "$rc" -eq 2 ] && continue
  if [ "$rc" -eq 0 ] && [ -n "$GS_AFTER" ]; then
    echo "$(date '+%F %T') [driver] running GS_AFTER: $GS_AFTER" >> "$LOG"
    bash -c "$GS_AFTER"
    echo "$(date '+%F %T') [driver] GS_AFTER exit $?" >> "$LOG"
  fi
  break
done
echo "$(date '+%F %T') [driver] end" >> "$LOG"
