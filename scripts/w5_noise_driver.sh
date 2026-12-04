#!/usr/bin/env bash
# W5 T13: chains `w5_noise.py queue` calls (110 min each) until the queue is done (exit 0) or stops
# (3 runaway, 4 budget, 5 no stable sigma, 6 projected > 20 h, 7 noise slows > 2x, 8 N1 failed).
# After exit 0 it runs scripts/w5_noise_after.sh if that file exists (decoders + report), so there is
# no idle gap. Start detached:
#   setsid nohup bash scripts/w5_noise_driver.sh > results/w5/noise/driver.out 2>&1 &
# One simulation process at a time: refuses to start if another queue or decoder run is active.
cd "$(dirname "$0")/.." || exit 1
LOG=results/w5/noise/run_log.txt
mkdir -p results/w5/noise
if pgrep -f "w5_noise.py queue|w5_gain_sweep.py queue|w5_noise_decode.py" > /dev/null; then
  echo "$(date '+%F %T') [driver] another run is active; not started" >> "$LOG"; exit 1
fi
echo "$(date '+%F %T') [driver] start (pid $$)" >> "$LOG"
while true; do
  python scripts/w5_noise.py queue --max-min 110
  rc=$?
  echo "$(date '+%F %T') [driver] queue exit $rc" >> "$LOG"
  [ "$rc" -eq 2 ] && continue
  if [ "$rc" -eq 0 ] && [ -f scripts/w5_noise_after.sh ]; then
    echo "$(date '+%F %T') [driver] running scripts/w5_noise_after.sh" >> "$LOG"
    bash scripts/w5_noise_after.sh
    echo "$(date '+%F %T') [driver] after exit $?" >> "$LOG"
  fi
  break
done
echo "$(date '+%F %T') [driver] end" >> "$LOG"
