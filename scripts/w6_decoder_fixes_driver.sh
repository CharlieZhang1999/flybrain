#!/bin/bash
# W6 T16 driver: the ablation steps in order, 4 workers x 1 thread, resumable (finished units are skipped).
# Usage: nohup bash scripts/w6_decoder_fixes_driver.sh > /dev/null 2>&1 &
cd "$(dirname "$0")/.." || exit 1
export PYTHONPATH=.
LOG=results/w6/decoder_fixes/run_log.txt
OUTD=results/w6/decoder_fixes
run() { python scripts/w6_decoder_fixes.py run --jobs "$1" --workers 4 --threads 1 >> $OUTD/stdout.txt 2>&1 \
          || echo "$(date '+%F %T') driver: $1 exited with $?" >> "$LOG"; }
run v1
run v2v3
run v4
run diag
run v2v3_cons
run v4_cons
run sweep
SEL=$(python scripts/w6_decoder_fixes.py select 2>> $OUTD/stdout.txt | tail -1)
echo "$(date '+%F %T') driver: selected $SEL" >> "$LOG"
# final: calib / full and shuffled / full and calib / no-hop-1 on 10 seeds; shuffled no-hop-1 and
# shuffled no-direct on 3 seeds (budget cut beyond the brief's list); calib no-direct = calib no-hop-1.
run "final:$SEL:calib:full"
run "finalcons:$SEL:calib:full"
run "final:$SEL:shuffle:full"
run "finalcons:$SEL:shuffle:full"
run "final:$SEL:calib:no_hop1"
run "finalcons:$SEL:calib:no_hop1"
run "final:$SEL:shuffle:no_hop1:3"
run "finalcons:$SEL:shuffle:no_hop1:3"
run "final:$SEL:shuffle:no_direct:3"
run "finalcons:$SEL:shuffle:no_direct:3"
# extra row (outside the brief): the final CEBRA with label-free early stopping on validation InfoNCE
run "es:calib:full"
run "escons:calib:full"
run "es:shuffle:full"
run "escons:shuffle:full"
run "es:calib:no_hop1"
run "escons:calib:no_hop1"
python scripts/w6_decoder_fixes.py summary >> $OUTD/stdout_summary.txt 2>&1 \
  || echo "$(date '+%F %T') driver: summary exited with $?" >> "$LOG"
echo "$(date '+%F %T') driver: ALL DONE" >> "$LOG"
