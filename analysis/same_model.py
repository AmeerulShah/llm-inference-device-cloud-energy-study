"""Same model on both sides: device decode energy per output token (Mac, MLX 4-bit, 512-token context) vs the cloud's measured curve for
the same model (ML.ENERGY, bf16, vLLM, LM Arena chat), x server boundary 1.8. Three pairs: Llama 3.1 8B and Qwen3-8B (dense), Qwen3-30B-A3B-Instruct-2507 (MoE).
Break-even concurrency at chip and whole-system (DEV_K) device boundaries. Output: data/derived/same_model.csv, paper/figs/fig_same_model.(pdf|png)"""
import sys, json, os
import numpy as np, pandas as pd
D, ME = sys.argv[1], sys.argv[2]; OUT = sys.argv[3] if len(sys.argv) > 3 else "paper/figs"; K = float(os.environ.get("DEV_K", 2.23)); B = 1.8
# (label, device variant, ML.ENERGY file). Cloud precision: bf16 for the first three, MXFP4 for gpt-oss (the same 4-bit experts as on the device).
# gpt-oss cloud data is the GPQA task (long reasoning outputs, ~2,100 tokens); the others are LM Arena chat.
PAIRS = [("Llama 3.1 8B (dense; cloud bf16)", "Meta-Llama-3.1-8B-Instruct-4bit", "meta-llama__Llama-3.1-8B-Instruct__lm-arena-chat.json"),
         ("Llama 3.1 8B (dense; both bf16)", "Meta-Llama-3.1-8B-Instruct-bf16", "meta-llama__Llama-3.1-8B-Instruct__lm-arena-chat.json"),
         ("Qwen3-8B (dense; cloud bf16)", "Qwen3-8B-4bit", "Qwen__Qwen3-8B__lm-arena-chat.json"),
         ("Qwen3-30B-A3B (MoE; cloud bf16)", "Qwen3-30B-A3B-Instruct-2507-4bit", "Qwen__Qwen3-30B-A3B-Instruct-2507__lm-arena-chat.json"),
         ("gpt-oss-20b (MoE; cloud MXFP4, GPQA)", "gpt-oss-20b-MXFP4-Q8", "openai__gpt-oss-20b__gpqa.json")]
S = pd.read_csv(f"{D}/A_summary.csv")
def curve(fn, gpu):
    f = json.load(open(f"{ME}/models/{fn}")); return np.array(sorted((c["avg_batch_size"], c["energy_per_token_joules"]) for c in f["configurations"] if c["gpu_model"] == gpu and c["num_gpus"] == 1))
def be(x, cv, b=None):
    j = cv[:, 1] * (B if b is None else b)
    if x >= j[0]: return np.nan, f"<{cv[0, 0]:.0f}"
    if x <= j[-1]: return np.nan, f">{cv[-1, 0]:.0f}"
    v = float(np.exp(np.interp(-np.log(x), -np.log(j), np.log(cv[:, 0])))); return v, f"{v:.0f}"
rows = []
for name, var, fn in PAIRS:
    d = S[(S.variant == var) & (S.kind == "decode") & (S.L == 512)]
    if d.empty: continue
    dj = float(d.E_J.iloc[0] / d.O.iloc[0])
    for gpu in ("H100", "B200"):
        cv = curve(fn, gpu)
        for bn, k in (("chip", 1.0), ("system", K)):
            v, s = be(dj * k, cv)
            _, s_lo = be(dj * k, cv, 1.0); _, s_hi = be(dj * k, cv, 2.4)  # server boundary range 1.0-2.4
            rows.append(dict(model=name, device_variant=var, gpu=gpu, device_boundary=bn, breakeven_beta1=s_lo, breakeven_beta2_4=s_hi, device_J_tok=dj * k, cloud_J_tok_8=B * cv[0, 1],
                             cloud_J_tok_64=B * float(np.exp(np.interp(np.log(64), np.log(cv[:, 0]), np.log(cv[:, 1])))), breakeven=s, breakeven_num=v))
R = pd.DataFrame(rows); R.to_csv(f"{D}/same_model.csv", index=False); pd.set_option("display.width", 200); print(R.round(3).to_string())
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 200, "savefig.bbox": "tight"})
C = ["#0072B2", "#56B4E9", "#009E73", "#D55E00", "#CC79A7"]
fig, ax = plt.subplots(figsize=(3.4, 2.6))
for (name, var, fn), c in zip(PAIRS, C):
    d = S[(S.variant == var) & (S.kind == "decode") & (S.L == 512)]
    if d.empty: continue
    cv = curve(fn, "H100"); dj = float(d.E_J.iloc[0] / d.O.iloc[0])
    ax.plot(cv[:, 0], B * cv[:, 1], color=c, lw=1.5, label=f"{name}: cloud H100")
    ax.axhline(K * dj, color=c, lw=1, ls="--")
ax.plot([], [], color="#555", ls="--", lw=1, label="same model on the Mac (whole system)")
ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xlabel("Concurrent requests on the cloud GPU"); ax.set_ylabel("Energy per output token (J)")
ax.legend(fontsize=5.5, loc="lower left", frameon=False)
os.makedirs(OUT, exist_ok=True); fig.savefig(f"{OUT}/fig_same_model.pdf"); fig.savefig(f"{OUT}/fig_same_model.png")
