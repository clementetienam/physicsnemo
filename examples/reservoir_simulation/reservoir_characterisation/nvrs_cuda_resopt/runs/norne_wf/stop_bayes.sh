#!/usr/bin/env bash
# stop the Bayesian HM chain (bayes_hm.sh and the HM it started)
for pat in bayes_hm.sh "DONE_TAG=bayes" post_train.sh torchrun run_inverse.py; do pkill -TERM -f "$pat"; done
sleep 8; pgrep -fa "run_inverse|bayes_hm|post_train" | grep -v pgrep | head
