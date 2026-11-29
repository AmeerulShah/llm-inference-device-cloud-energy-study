#!/bin/bash
# Fetches config.json of every model variant (architecture facts for the energy model). Small files.
cd ${PROJ:?export PROJ=<repository root>}; mkdir -p data/model_configs
for r in Qwen2.5-0.5B-Instruct Qwen2.5-1.5B-Instruct Qwen2.5-3B-Instruct Qwen2.5-7B-Instruct Qwen2.5-14B-Instruct Llama-3.2-1B-Instruct Llama-3.2-3B-Instruct Meta-Llama-3.1-8B-Instruct gemma-3-1b-it gemma-3-4b-it Phi-4-mini-instruct Mistral-7B-Instruct-v0.3 Qwen3-1.7B Qwen3-4B Qwen3-8B; do
  for p in 4bit 8bit bf16; do
    curl -sfL "https://huggingface.co/mlx-community/$r-$p/resolve/main/config.json" -o "data/model_configs/$r-$p.json" || rm -f "data/model_configs/$r-$p.json"
  done
done
ls data/model_configs | wc -l
