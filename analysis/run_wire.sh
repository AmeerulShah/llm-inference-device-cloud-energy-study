#!/bin/bash
# Wire-byte measurement (network transfer per output token). Run under run_guarded.sh.
set -u
cd "$(dirname "$0")/.."
source env.sh
PY=/usr/bin/python3
GGUF=$(find "$LAB/hf-home" -name 'qwen2.5-3b-instruct-q4_k_m.gguf' | head -1)
llama-server -m "$GGUF" -c 4096 --port 8099 -ngl 99 >logs/wire_llama_server.log 2>&1 &
SP=$!
for i in $(seq 1 60); do curl -s localhost:8099/health | grep -q ok && break; sleep 2; done
$PY analysis/wire_bytes.py --base http://127.0.0.1:8099 --label llama.cpp --out data/derived/wire_bytes_llamacpp.csv
kill $SP; wait $SP 2>/dev/null
MLX=$(ls -d "$LAB"/hf-home/hub/models--mlx-community--Qwen2.5-3B-Instruct-4bit 2>/dev/null | head -1)
if [ -n "$MLX" ] && [ -x "$LAB/venv/bin/mlx_lm.server" ]; then
  HF_HUB_OFFLINE=1 "$LAB/venv/bin/mlx_lm.server" --model mlx-community/Qwen2.5-3B-Instruct-4bit --port 8098 >logs/wire_mlx_server.log 2>&1 &
  SP=$!
  for i in $(seq 1 60); do curl -s -o /dev/null -w '%{http_code}' localhost:8098/v1/models | grep -q 200 && break; sleep 2; done
  $PY analysis/wire_bytes.py --base http://127.0.0.1:8098 --label mlx --model mlx-community/Qwen2.5-3B-Instruct-4bit --out data/derived/wire_bytes_mlx.csv
  kill $SP; wait $SP 2>/dev/null
else
  echo "no mlx model found"
fi
echo WIRE_DONE
