#!/bin/bash
# Second runtime for the wire-byte measurement: mlx_lm.server (OpenAI-compatible), Qwen2.5-0.5B 4-bit (public MLX conversion).
set -u
cd "$(dirname "$0")/.."
source env.sh
export HF_HUB_DISABLE_TELEMETRY=1
lab/venv/bin/mlx_lm.server --model mlx-community/Qwen2.5-0.5B-Instruct-4bit --port 8098 >logs/wire_mlx_server.log 2>&1 &
SP=$!
for i in $(seq 1 90); do curl -s -o /dev/null -w '%{http_code}' localhost:8098/v1/models | grep -q 200 && break; sleep 2; done
/usr/bin/python3 analysis/wire_bytes.py --base http://127.0.0.1:8098 --label mlx-lm --model mlx-community/Qwen2.5-0.5B-Instruct-4bit --max-tokens 128 --out data/derived/wire_bytes_mlx.csv
kill $SP; wait $SP 2>/dev/null
echo WIRE_MLX_DONE
