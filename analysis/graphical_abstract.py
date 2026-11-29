"""Graphical abstract: one curve reconciles the published answers. Cloud energy per output token falls with concurrency (ML.ENERGY, Llama 3.1 8B, H100, x1.8 server);
the same model on the Mac is a flat line (whole-system). Batch-1 cloud (extrapolated from LLM-PowerTrace's 17-72x batching gain) is where on-device wins big (Li, Islam & Ren 2025);
batched servers are where the cloud wins (Guégain & Coignion 2026; Google fleet 2025). Output: paper/figs/fig_graphical_abstract.(pdf|png)"""
import sys, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
D = sys.argv[1] if len(sys.argv) > 1 else "data/derived"; OUT = sys.argv[2] if len(sys.argv) > 2 else "paper/figs"; K = 2.23; B = 1.8
LOAD = np.array([8, 16, 32, 64, 96, 128, 192, 256, 384, 512.]); JT = np.array([0.455, 0.263, 0.165, 0.119, 0.103, 0.095, 0.084, 0.077, 0.074, 0.070])
S = pd.read_csv(f"{D}/A_summary.csv"); d = S[(S.variant == "Meta-Llama-3.1-8B-Instruct-4bit") & (S.kind == "decode") & (S.L == 512)]
dev = K * float(d.E_J.iloc[0] / d.O.iloc[0]); moe = S[(S.variant == "Qwen3-30B-A3B-Instruct-2507-4bit") & (S.kind == "decode") & (S.L == 512)]
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 200, "savefig.bbox": "tight"})
fig, ax = plt.subplots(figsize=(5.2, 3.0))
ax.plot(LOAD, B * JT, color="#000", lw=2, label="Cloud GPU (H100, server level), measured")
lo, hi = B * 0.077 * 17, B * 0.077 * 72
ax.plot([1, 1], [lo, hi], color="#000", lw=6, alpha=0.25, solid_capstyle="butt"); ax.plot([1, 8], [np.sqrt(lo * hi), B * JT[0]], color="#000", lw=1, ls=":")
ax.axhline(dev, color="#0072B2", lw=2, label="Same model on a laptop (whole system), measured")
ax.fill_between([0.8, 600], dev, 20, color="#0072B2", alpha=0.07); ax.fill_between([0.8, 600], 0.05, dev, color="#999", alpha=0.07)
ax.text(300, 12, "cloud curve above the line:\ndevice uses less energy", ha="right", va="top", fontsize=6.5, color="#0072B2"); ax.text(1.1, 0.3, "below the line:\ncloud uses less energy", ha="left", fontsize=6.5, color="#444")
g1 = np.sqrt(lo * hi)  # extrapolated batch-1 point; crossing on the log-log segment from batch 1 to batch 8
xb = float(np.exp(np.interp(-np.log(dev), -np.log([g1] + list(B * JT)), np.log([1] + list(LOAD)))))
ax.annotate("Batch-1 cloud (extrapolated):\non-device wins (Li et al. 2025:\n93% less on a phone vs A100)", (1, np.sqrt(lo * hi)), xytext=(1.6, 7), fontsize=6.5, arrowprops=dict(arrowstyle="-", lw=0.6))
ax.annotate("Batched servers:\ncloud wins (Guégain &\nCoignion 2026: 3x)", (128, B * 0.095), xytext=(60, 0.6), fontsize=6.5, arrowprops=dict(arrowstyle="-", lw=0.6))
ax.plot([256], [1.4 * 1.72 * 0.077], "*", color="#000", ms=9); ax.annotate("Fleet-calibrated\n(Google 2025)", (256, 1.4 * 1.72 * 0.077), xytext=(230, 0.07), fontsize=6.5)
ax.annotate(f"Break-even: the laptop uses less energy only\nbelow ~{xb:.0f} concurrent requests per GPU", (xb, dev), xytext=(9, 1.6), fontsize=7, color="#0072B2", fontweight="bold", arrowprops=dict(arrowstyle="->", lw=0.8, color="#0072B2"))
ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xlim(0.8, 600); ax.set_ylim(0.06, 20)
ax.set_xlabel("Concurrent requests served by the cloud GPU"); ax.set_ylabel("Energy per output token (J)")
ax.legend(fontsize=6.5, loc="lower left", frameon=False)
os.makedirs(OUT, exist_ok=True); fig.savefig(f"{OUT}/fig_graphical_abstract.pdf"); fig.savefig(f"{OUT}/fig_graphical_abstract.png"); print("break-even", xb, "dev", dev)
