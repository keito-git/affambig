#!/bin/bash
# Sequential GPU queue (one job at a time on the shared GPU). Waits for g1 to finish first.
cd /root/ins_aura_rev1
while pgrep -f g1_qwen_scoring.py > /dev/null; do sleep 30; done
PY=".venv/bin/python"
run() { echo "=== $* $(date -u)"; nice -n 10 $PY "$@" > "logs/$(echo $* | tr ' /' '__').log" 2>&1; echo "exit $? $(date -u)"; }
until [ -f logs/dl.log ] && grep -q UNZIPPED logs/dl.log; do sleep 30; done
run code/g3_ser.py
run code/g2_adaptation.py nli 0
for s in 1 2 3; do run code/g2_adaptation.py roberta $s; done
for s in 1 2; do run code/g2_adaptation.py qwen $s; done
echo "QUEUE DONE $(date -u)"
