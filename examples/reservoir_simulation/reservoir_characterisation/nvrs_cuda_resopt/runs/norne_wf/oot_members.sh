#!/usr/bin/env bash
# Out-of-time test on several held-out members, one after another on the Ada; log: oot_run.log
cd "$(dirname "$0")"
source /root/physicsnemo_venv/bin/activate
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
while pgrep -f "oot_extrapolate.py.*score-only" >/dev/null; do sleep 5; done
MEMBERS="${OOT_MEMBERS:-100 102 104 107 109}"
echo "== out-of-time on members $MEMBERS starts $(date)" > oot_run.log
for m in $MEMBERS; do
  echo "== member $m $(date)" >> oot_run.log
  python -W ignore oot_extrapolate.py --end-day "${OOT_END_DAY:-3650}" --dt "${OOT_DT:-30}" --member "$m" --gpu 1 >> oot_run.log 2>&1
  echo "== member $m exit $? $(date)" >> oot_run.log
done
echo "== all members done $(date)" >> oot_run.log
