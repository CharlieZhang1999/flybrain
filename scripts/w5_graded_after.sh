#!/usr/bin/env bash
# W5 T14: decoders (resumable: finished rows and cached folds are skipped), then the report.
# Scope set by the Lead on 6 Dec (time: about 18 h projected for every GRU row, ~133k active inputs against
# ~7.5k in the control): no_hop1 (H3's track) with linear + GRU on both wirings; full and no_direct with the
# linear decoder (+ its permuted control) only, GRU skipped. Waits for a running decoder process first.
#   setsid nohup bash scripts/w5_graded_after.sh > results/w5/graded/after.out 2>&1 &
cd "$(dirname "$0")/.." || exit 1
LOG=results/w5/graded/run_log.txt
while pgrep -f "w5_graded.py (queue|pilot_b|run)|w5_graded_decode.py" > /dev/null; do sleep 30; done
run() {
  echo "$(date '+%F %T') [after] decoders $* start" >> "$LOG"
  python scripts/w5_graded_decode.py "$@" --threads 4 >> results/w5/graded/decode_stdout.txt 2>&1
  rc=$?
  echo "$(date '+%F %T') [after] decoders $* exit $rc" >> "$LOG"
  [ "$rc" -ne 0 ] && exit "$rc"
}
run --tracks no_hop1
run --tracks full --models linear
run --tracks no_direct --models linear
python scripts/w5_graded_report.py all > results/w5/graded/report_stdout.txt 2>&1
rc=$?
echo "$(date '+%F %T') [after] report exit $rc" >> "$LOG"
