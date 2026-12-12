#!/usr/bin/env bash
# Out-of-time-step-distribution stress test.
# The surrogate was trained on report steps up to day 3312 (1 Dec 2006). This copies the deck to
# simulator_data_oot (the original FULLNORNE.DATA and NORPT_NOKH.SCH are never touched), adds 11 report
# steps from 1 Jan 2007 to 4 Nov 2007 (day 3650, the placement horizon) with the last well controls
# held, then runs the all-steps compare on it: NVRS-CUDA vs the surrogate over every step, the last 11
# outside the time range the surrogate ever saw. Report: COMPARE_RESULTS/<model>/ALL_STEPS_258.
set -u
R=$(cd "$(dirname "$0")/../.." && pwd)
SRC=$R/surrogate/simulator_data
OOT=$R/surrogate/simulator_data_oot
rm -rf "$OOT" && mkdir -p "$OOT"
for f in "$SRC"/*; do
  case "$(basename "$f")" in Flow_before_*|*.RSM|*.UNRST|*.SMSPEC|*.UNSMRY) continue;; esac
  cp -r "$f" "$OOT"/
done
python3 - "$OOT/NORPT_NOKH.SCH" <<'PY'
import sys
p = sys.argv[1]
s = open(p, newline="").read()
nl = "\r\n" if "\r\n" in s else "\n"
i = s.rstrip().rfind("END")
assert i > 0 and s[i:].strip() == "END", "schedule does not end with END"
dates = ["1 'JAN' 2007", "1 'FEB' 2007", "1 'MAR' 2007", "1 'APR' 2007", "1 'MAY' 2007", "1 'JUN' 2007",
         "1 'JUL' 2007", "1 'AUG' 2007", "1 'SEP' 2007", "1 'OCT' 2007", "4 'NOV' 2007"]
add = nl.join(["-- out-of-time stress test: 11 report steps past day 3312, last controls held", ""] +
              [f"DATES{nl} {d} /{nl}/{nl}" for d in dates])
open(p, "w", newline="").write(s[:i] + add + nl + "END" + nl)
print("schedule extended:", len(dates), "steps to 4 NOV 2007 (day 3650)")
PY
cd "$R/surrogate/src" || exit 1
export NORNE_ALL_STEPS=1 NORNE_ALL_STEPS_N=258
python inference.py custom.fno_type=PINO custom.ntrain=${NTRAIN:-110} custom.interest=No custom.enter=No \
  custom.file_response=no custom.reset_models=No custom.model_Distributed=2 \
  custom.file_location=../simulator_data_oot custom.DECK=../simulator_data_oot/FULLNORNE.DATA
