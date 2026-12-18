#!/usr/bin/env python3
"""Measured data-center side from the ML.ENERGY Benchmark v3 (H100/B200).

Measured, citable data-center energy curves
(ML.ENERGY Benchmark, NeurIPS D&B 2025; HF dataset ml-energy/benchmark-v3, gated, free, auto-approved).

On the Mac (set HF_TOKEN in the environment; the script only reads it):
    pip install mlenergy-data           # Apache-2.0 toolkit, v0.5.0 inspected 2026-12-16
    export HF_TOKEN=...                  # his own token, never written to disk by this script
    python3 load_mlenergy.py --out dc_energy.csv
    python3 load_mlenergy.py --selftest
"""
import argparse, csv, os, statistics, sys

FIELDS = ["model_id", "gpu_model", "num_gpus", "max_num_seqs", "avg_batch_size",
          "energy_per_token_joules", "energy_per_request_joules", "avg_power_watts",
          "output_throughput_tokens_per_sec", "total_params_billions", "weight_precision", "task"]

def keep(r, min_b=6.0, max_b=9.0, gpus=("H100", "B200"), single_gpu=True):
    """Dense 7-8B-class models on one H100/B200: the server-side analogue of the on-device models."""
    g = str(r["gpu_model"])
    return (min_b <= float(r["total_params_billions"]) <= max_b
            and any(x in g for x in gpus)
            and (not single_gpu or int(r["num_gpus"]) == 1)
            and r.get("is_stable", True))

def summarize(rows):
    """One row per (model, gpu, max_num_seqs); energy is measured (Zeus/NVML, GPU-level)."""
    out = [{k: r.get(k) for k in FIELDS} for r in rows if keep(r)]
    out.sort(key=lambda x: (x["model_id"], x["gpu_model"], int(x["max_num_seqs"])))
    return out

def write_csv(rows, path):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS); w.writeheader(); w.writerows(rows)

def load_rows():
    if not os.environ.get("HF_TOKEN"):
        sys.exit("HF_TOKEN is not set. Request access at huggingface.co/datasets/ml-energy/benchmark-v3, then export HF_TOKEN.")
    from mlenergy.data.records.runs import LLMRuns
    runs = LLMRuns.from_hf().stable()          # stable runs only (toolkit default definition)
    return runs.to_dataframe().to_dict("records")

def selftest():
    fake = [
        dict(model_id="meta-llama/Llama-3.1-8B-Instruct", gpu_model="H100", num_gpus=1, max_num_seqs=128,
             avg_batch_size=120.0, energy_per_token_joules=0.05, energy_per_request_joules=12.0, avg_power_watts=600.0,
             output_throughput_tokens_per_sec=9000.0, total_params_billions=8.0, weight_precision="bf16", task="chat", is_stable=True),
        dict(model_id="meta-llama/Llama-3.1-8B-Instruct", gpu_model="H100", num_gpus=1, max_num_seqs=8,
             avg_batch_size=8.0, energy_per_token_joules=0.30, energy_per_request_joules=70.0, avg_power_watts=350.0,
             output_throughput_tokens_per_sec=1100.0, total_params_billions=8.0, weight_precision="bf16", task="chat", is_stable=True),
        dict(model_id="meta-llama/Llama-3.1-70B-Instruct", gpu_model="H100", num_gpus=4, max_num_seqs=64,
             avg_batch_size=60.0, energy_per_token_joules=0.4, energy_per_request_joules=90.0, avg_power_watts=2400.0,
             output_throughput_tokens_per_sec=3000.0, total_params_billions=70.0, weight_precision="bf16", task="chat", is_stable=True),
        dict(model_id="Qwen/Qwen3-8B", gpu_model="B200", num_gpus=1, max_num_seqs=256, avg_batch_size=240.0,
             energy_per_token_joules=0.03, energy_per_request_joules=9.0, avg_power_watts=800.0,
             output_throughput_tokens_per_sec=20000.0, total_params_billions=8.2, weight_precision="bf16", task="chat", is_stable=False),
    ]
    s = summarize(fake)
    assert [x["max_num_seqs"] for x in s] == [8, 128], s       # 70B multi-GPU and the unstable run dropped; sorted by batch
    assert s[0]["energy_per_token_joules"] > s[1]["energy_per_token_joules"]   # energy/token falls with batch
    import tempfile
    p = os.path.join(tempfile.mkdtemp(), "t.csv"); write_csv(s, p)
    assert open(p).read().splitlines()[0].split(",")[0] == "model_id"
    print("selftest PASS:", len(s), "rows; J/token at batch 8 vs 128 =",
          s[0]["energy_per_token_joules"], s[1]["energy_per_token_joules"])

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="dc_energy.csv"); ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest: selftest()
    else:
        rows = summarize(load_rows()); write_csv(rows, a.out)
        print(f"wrote {len(rows)} rows to {a.out}; models: {sorted({r['model_id'] for r in rows})}")
