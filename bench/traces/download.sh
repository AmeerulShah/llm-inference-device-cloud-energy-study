#!/bin/bash
# Downloads the public request traces (GitHub release assets) into data/traces/. Resumable (curl -C -).
# Usage: download.sh small | large
cd ${PROJ:?export PROJ=<repository root>}/data/traces
A=https://github.com/Azure/AzurePublicDataset/releases/download
SMALL="https://github.com/uw-syfi/TraceLab/releases/download/v0.0.2/syfi_coding_trace.jsonl.gz
https://github.com/HPMLL/BurstGPT/releases/download/v2.0/BurstGPT_without_fails_1.csv
$A/ghcp-coding-agent-2026/date.2026-06-06.tar.gz"
LARGE="https://github.com/HPMLL/BurstGPT/releases/download/v2.0/BurstGPT_without_fails_2.csv
https://github.com/HPMLL/BurstGPT/releases/download/v2.0/BurstGPT_without_fails_3.csv
$A/dataset-llm-2024/AzureLLMInferenceTrace_code_1week.csv
$A/dataset-llm-2024/AzureLLMInferenceTrace_conv_1week.csv
$A/ghcp-coding-agent-2026/date.2026-06-01.tar.gz
$A/ghcp-coding-agent-2026/date.2026-06-02.tar.gz
$A/ghcp-coding-agent-2026/date.2026-06-03.tar.gz
$A/ghcp-coding-agent-2026/date.2026-06-04.tar.gz
$A/ghcp-coding-agent-2026/date.2026-06-05.tar.gz
$A/ghcp-coding-agent-2026/date.2026-06-07.tar.gz"
LIST=$SMALL; [ "$1" = large ] && LIST=$LARGE
for u in $LIST; do
  f=$(basename "$u"); echo "$(date) $f"
  [ -f "$f.ok" ] && { echo "skip $f (already complete)"; continue; }
  curl -sSL --retry 5 -C - -o "$f" "$u" && { touch "$f.ok"; echo "ok $f $(stat -f %z "$f")"; } || echo "FAIL $f"
done
echo "DONE $1 $(date)"
