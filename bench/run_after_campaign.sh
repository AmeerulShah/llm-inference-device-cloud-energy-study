#!/bin/bash
# Waits for the MLX campaign to finish, then runs block B (llama.cpp), then block G (gap-analysis additions).
source ${PROJ:?export PROJ=<repository root>}/env.sh
cd "$PROJ"
sleep 30
while pgrep -f "bench/campaign.py" >/dev/null; do sleep 60; done
# traces: download the large files and reduce all traces to per-call token rows (no measurement running at this point)
/bin/bash bench/traces/download.sh large >> data/traces/download_large.log 2>&1
python bench/traces/reduce.py data/traces data/traces/reduced >> data/traces/reduce.log 2>&1
# power guard: need a >= 60 W adapter (a 30 W adapter power-limits the chip under load; data/conditions.txt)
adapter_w() { W=$(ioreg -rw0 -c AppleSmartBattery | grep -oE '"AdapterDetails" = \{[^}]*' | grep -oE '"Watts"=[0-9]+' | head -1 | cut -d= -f2); echo "${W:-0}"; }
while [ "$(adapter_w)" -lt 60 ]; do echo "$(date) WAITING_FOR_POWER adapter=$(adapter_w)W" > data/status.txt; sleep 60; done
caffeinate -ims python bench/llamacpp_block.py >> data/blockB.log 2>&1; echo "EXIT $? $(date)" >> data/blockB.log
caffeinate -ims python bench/block_g.py >> data/blockG.log 2>&1; echo "EXIT $? $(date)" >> data/blockG.log
