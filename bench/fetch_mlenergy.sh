#!/bin/bash
# Public ML.ENERGY leaderboard data (measured H100/B200 GPU energy, vLLM) for the cloud side of the device-vs-cloud comparison.
cd ${PROJ:?export PROJ=<repository root>}/data/cloud_mlenergy
B=https://raw.githubusercontent.com/ml-energy/leaderboard/7885788e837b80ad172e02e6e8c47e8d0b85520e/public/data
for f in index.json tasks/lm-arena-chat.json tasks/gpqa.json models/meta-llama__Llama-3.1-8B-Instruct__lm-arena-chat.json models/Qwen__Qwen3-8B__lm-arena-chat.json models/Qwen__Qwen3-8B__gpqa.json models/Qwen__Qwen3-14B__lm-arena-chat.json models/google__gemma-3-12b-it__lm-arena-chat.json models/Qwen__Qwen3-32B__lm-arena-chat.json models/Qwen__Qwen3-30B-A3B-Instruct-2507__lm-arena-chat.json models/Qwen__Qwen3-30B-A3B-Thinking-2507__gpqa.json models/openai__gpt-oss-20b__gpqa.json tasks/sourcegraph-fim.json; do
  mkdir -p "$(dirname "$f")"; curl -sfL "$B/$f" -o "$f" && echo "ok $f" || echo "FAIL $f"
done
curl -s https://api.github.com/repos/ml-energy/leaderboard | /usr/bin/python3 -c 'import json,sys; d=json.load(sys.stdin); print("license", d.get("license"))'
