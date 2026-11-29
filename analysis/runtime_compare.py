"""Block B: llama.cpp (Metal, GGUF) vs MLX on the same models and comparable quantization. llama-bench runs `reps` repetitions inside one window,
so energy per run = window energy / reps. Decode: llama-bench generates n tokens from an empty context; MLX decode is measured at a 512-token context.
Output: data/derived/runtime_compare.csv  Usage: python runtime_compare.py <derived_dir> <llamacpp_blockB.jsonl>"""
import sys, json
import pandas as pd
D, F = sys.argv[1], sys.argv[2]
S = pd.read_csv(f"{D}/A_summary.csv")
MAP = {"qwen2.5-0.5b-instruct": "Qwen2.5-0.5B-Instruct", "qwen2.5-3b-instruct": "Qwen2.5-3B-Instruct", "llama-3.2-3b-instruct": "Llama-3.2-3B-Instruct"}
rows = []
for r in map(json.loads, open(F)):
    if r.get("rc") != 0 or r["kind"] == "load_only": continue
    fn = r["file"].split("/")[-1].lower().replace(".gguf", ""); base, q = fn.rsplit("-", 1)
    prec = "4bit" if q.startswith("q4") else "8bit"; e = sum(r["energy_mj"][k] for k in ("cpu", "gpu", "dram", "ane")) / 1000 / r["reps"]
    toks = r["n"] if r["kind"] == "decode" else r["p"]
    v = f"{MAP[base]}-{prec}"
    m = S[(S.variant == v) & (S.kind == r["kind"]) & (S.L == (512 if r["kind"] == "decode" else r["p"]))]
    mlx = float(m.E_J.iloc[0] / (m.O.iloc[0] if r["kind"] == "decode" else m.L.iloc[0])) if len(m) else float("nan")
    rows.append(dict(model=MAP[base], gguf_quant=q.upper(), mlx_prec=prec, gpu_layers=r.get("ngl"), kind=r["kind"], tokens=toks,
                     llamacpp_J_per_token=e / toks, mlx_J_per_token=mlx, ratio_llamacpp_over_mlx=(e / toks) / mlx if mlx == mlx else float("nan")))
R = pd.DataFrame(rows); R.to_csv(f"{D}/runtime_compare.csv", index=False); pd.set_option("display.width", 200); print(R.round(3).to_string())
