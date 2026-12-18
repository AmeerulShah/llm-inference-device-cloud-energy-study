# LLM inference device-cloud energy study

Code and data for a study of break-even cloud concurrency and energy-aware placement of large language model (LLM) inference between personal devices and the data center, by Ameerul Ali Shah Pattan. The study measures the energy, latency and answer quality of 35 variants of 15 open LLMs on an Apple M4 Pro laptop, calibrates the laptop's on-chip energy counters to whole-system energy, compares every device option at equal quality with measured cloud GPU energy curves on six public production traces of chat, code and agent requests, and evaluates a load-aware placement rule against device-first and cloud-only deployment.

## What is here

| Path | Contents |
|---|---|
| `env.sh`, `setup.sh` | Environment (everything stays inside the repository) and one-time setup: Python 3.12 venv with mlx-lm, zeus-apple-silicon and the analysis packages |
| `bench/campaign.py` | Main measurement campaign per model variant: load (D), prefill / decode / combined (A), prompt cache (C), quality on GSM8K, MMLU and HumanEval (E). Energy from the chip counters (CPU, GPU, DRAM, Neural Engine) |
| `bench/block_f.py` | Live replay: real requests from the six traces run on the variant each policy chose |
| `bench/block_g.py`, `bench/block_g5.py` | Batch size, 30-minute sustained load and thermals, reasoning mode, macOS Low Power Mode as a power cap |
| `bench/block_h.py`, `bench/block_h2.py` | Whole-system calibration: idle / decode / idle / prefill / idle protocol against the battery controller's system-load telemetry (`block_h2.py` takes `H_TAG`, `H_REPO` and `H_ANY_POWER` for the second run) |
| `bench/block_m.py`, `bench/block_s.py`, `bench/block_s2.py`, `bench/block_s3.py` | Same model on both sides: Qwen3-30B-A3B (mixture of experts), Qwen3-8B, gpt-oss-20b, Llama 3.1 8B in bf16 |
| `bench/llamacpp_block.py` | Second runtime: llama.cpp (Metal and CPU) against MLX |
| `bench/soc_temp.py` | Chip temperature without sudo |
| `bench/run_campaign.sh`, `bench/run_after_campaign.sh` | Run order of the measurement blocks |
| `bench/fetch_configs.sh`, `bench/fetch_mlenergy.sh` | Model `config.json` files; ML.ENERGY cloud measurements pinned to commit `7885788` |
| `bench/traces/` | Download (`download.sh`, `list_assets.sh`) and reduction (`reduce.py`) of the six public traces to one row per model call |
| `analysis/aggregate.py` | Raw records to tidy tables in `data/derived/` |
| `analysis/energy_model.py`, `analysis/energy_physics.py`, `analysis/predictor_compare.py` | Per-variant energy fits; physics-based energy model; comparison with XGBoost, random forest and k-nearest neighbours on unseen models |
| `analysis/policy.py` | Device and cloud energy, latency and quality per request; equal-quality placement policy |
| `analysis/verdict.py`, `analysis/robustness.py`, `analysis/request_map.py`, `analysis/same_model.py`, `analysis/extensions.py`, `analysis/moe.py` | Main results: savings per request class with bootstrap intervals, Monte Carlo over cloud inputs, break-even by request shape, same-model break-even |
| `analysis/pareto.py`, `analysis/code_latency.py`, `analysis/quality_stats.py`, `analysis/runtime_compare.py`, `analysis/trace_stats.py` | Configuration choice without measurement, code-completion latency, paired bootstrap of quality, runtime comparison, trace statistics |
| `analysis/device_first.py`, `analysis/devfirst_tables.py` | Load-aware placement against device-first and cloud-only deployment (savings table and its numbers) |
| `analysis/export_f.py`, `analysis/live_replay.py` | Live-replay request list and its evaluation |
| `analysis/score_humaneval.py` | Runs HumanEval unit tests on generated code (run it in an isolated sandbox) |
| `analysis/paper_numbers.py`, `analysis/figures.py`, `analysis/graphical_abstract.py` | Every number, table and figure in the paper |
| `data/derived/` | Derived datasets used by the paper (per-run energy and time, fits, policy results, verdicts, robustness draws, live replay) |
| `data/raw.tar.gz` | Raw measurement records (JSON lines, one per measurement window) and generated answers, including `raw_powerlimited/` (runs on a 30 W adapter, excluded from the main results) |
| `data/model_configs.tar.gz` | `config.json` of every model variant (architecture facts for the physics model) |
| `reproducibility/` | `ENVIRONMENT.md` (machine, OS and package versions), `logs.tar.gz` (campaign logs, power conditions, interference windows) and `MANIFEST.sha256` |

The reduced traces (`traces_reduced.tar`, 600 MB) are archived with this code on Zenodo (DOI in the paper's data-availability statement).

## Break-even, measured-only, repetition and network analyses

| Path | Contents |
|---|---|
| `bench/block_r.py`, `analysis/block_r_stats.py`, `data/raw/blockR.jsonl` | 30-repetition replication of the headline device measurements and its statistics (medians, 95% intervals) |
| `analysis/breakeven.py` | Break-even cloud concurrency per device class, from measured curves only |
| `analysis/load_mlenergy.py` | Measured H100 and B200 energy curves from the ML.ENERGY Benchmark v3 (fetched with your own Hugging Face token, not redistributed) |
| `analysis/measured_only.py` | Placement results using measured quantities only |
| `analysis/wire_bytes.py`, `analysis/run_wire.sh`, `analysis/run_wire_mlx.sh` | Network bytes of streamed and non-streamed responses (llama.cpp and MLX servers) |
| `analysis/network_sensitivity.py`, `analysis/network_table.py` | Effect of measured network bytes on the break-even, and its table |
| `data/derived/devices_phone_cai2026.csv` | Published phone system-on-chip energy points used as an independent cross-check (source cited in the article) |
| `data/derived/` (new CSVs and `network_table.tex`) | Derived results used in the figures and tables |

## Inputs

| Input | Source | License |
|---|---|---|
| Azure LLM inference traces 2024 (chat and code) | `https://github.com/Azure/AzurePublicDataset` (`dataset-llm-2024`) | CC BY 4.0 |
| GitHub Copilot coding-agent traces 2026 | `https://github.com/Azure/AzurePublicDataset` (`ghcp-coding-agent-2026`) | CC BY 4.0 |
| BurstGPT | `https://github.com/HPMLL/BurstGPT` (v2.0) | CC BY 4.0 |
| TraceLab coding traces (Claude Code and Codex) | TraceLab (SyFI Lab, University of Washington), `https://tracelab.cs.washington.edu` (v0.0.2) | CC BY 4.0 |
| Cloud GPU energy curves | ML.ENERGY leaderboard data, `https://github.com/ml-energy/leaderboard` at commit `7885788e837b80ad172e02e6e8c47e8d0b85520e` | Not redistributed; `bench/fetch_mlenergy.sh` downloads it |
| Models | MLX community and model-vendor repositories on Hugging Face (names in `data/derived/A_summary.csv`) | Their own licenses |

`traces_reduced.tar` is a modification of the four traces above: one row per model call with token counts only (prompt, cached prompt, output), no text. The original licenses and attribution requirements apply to it.

## Reproduce

Measurements need an Apple Silicon Mac (macOS 26, 24 GB or more of memory) on a 60 W or larger adapter; analysis runs anywhere with Python 3.12.

```bash
export PROJ=$(pwd)
source env.sh && bash setup.sh
bash bench/fetch_configs.sh && bash bench/fetch_mlenergy.sh
bash bench/traces/download.sh small && bash bench/traces/download.sh large
python bench/traces/reduce.py                     # writes data/traces/reduced/
bash bench/run_campaign.sh                        # blocks D, A, C, E for every variant
bash bench/run_after_campaign.sh                  # llama.cpp and block G
python bench/block_h.py                           # whole-system calibration, run 1
H_TAG=blockH2 H_REPO=mlx-community/Llama-3.2-3B-Instruct-4bit H_ANY_POWER=1 python bench/block_h2.py   # run 2
python bench/block_m.py; python bench/block_s.py; python bench/block_s2.py; python bench/block_s3.py
```

To rerun the analysis from the released data instead, unpack `data/raw.tar.gz` and `data/model_configs.tar.gz` into `data/`, fetch the ML.ENERGY files, and unpack `traces_reduced.tar` from Zenodo into `data/traces/reduced/`:

```bash
T=data/traces/reduced/*.csv.gz
python analysis/aggregate.py data/raw data/derived
python analysis/energy_model.py data/derived && python analysis/predictor_compare.py data/derived data/model_configs
DEV_KS=1,2.23 python analysis/verdict.py data/derived $T
python analysis/robustness.py data/derived $T
python analysis/request_map.py data/derived && python analysis/same_model.py data/derived data/cloud_mlenergy
python analysis/extensions.py data/derived data/cloud_mlenergy && python analysis/moe.py data/derived data/cloud_mlenergy
python analysis/pareto.py data/derived data/model_configs data/raw $T
python analysis/device_first.py data/derived data/derived/devfirst.csv $T
python analysis/code_latency.py data/derived data/traces/reduced/azure2024_code.csv.gz data/raw
python analysis/quality_stats.py data/derived data/raw
python analysis/runtime_compare.py data/derived data/raw/llamacpp_blockB.jsonl
python analysis/live_replay.py data/derived data/raw/blockF.jsonl
mkdir -p paper/tables paper/figs && python analysis/paper_numbers.py data/derived paper && python analysis/figures.py data/derived paper/figs && python analysis/devfirst_tables.py data/derived/devfirst.csv paper
```

Absolute paths in the raw records are shortened to `$PROJ` (the repository root on the measuring machine).

## Provenance

Run `sha256sum -c reproducibility/MANIFEST.sha256` from the repository root to check that no file has changed since release; the `archive/` line checks once `traces_reduced.tar` is downloaded into `archive/`.

## License

Code: MIT (`LICENSE`). Derived data: CC BY 4.0. The input traces keep their original licenses.
