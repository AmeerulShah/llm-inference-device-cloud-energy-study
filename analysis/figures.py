"""Paper figures from data/derived (works on partial data). Okabe-Ito colors plus markers and direct labels (CVD-safe secondary encoding)."""
import sys, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
D = sys.argv[1] if len(sys.argv) > 1 else "data/derived"; OUT = sys.argv[2] if len(sys.argv) > 2 else "paper/figs"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.5,
                     "lines.linewidth": 1.5, "lines.markersize": 4, "legend.frameon": False, "figure.dpi": 200, "savefig.bbox": "tight"})
PREC_C = {"4bit": "#0072B2", "8bit": "#E69F00", "bf16": "#009E73"}
FAM_M = {"qwen2.5": "o", "llama3": "s", "gemma3": "^", "phi4": "D", "mistral": "v"}
FAM_C = {"qwen2.5": "#0072B2", "llama3": "#E69F00", "gemma3": "#009E73", "phi4": "#CC79A7", "mistral": "#D55E00"}
S = pd.read_csv(f"{D}/A_summary.csv")
W1, W2 = 3.4, 2.3  # single-column size (inches)

def save(fig, name): fig.savefig(f"{OUT}/{name}.pdf"); fig.savefig(f"{OUT}/{name}.png"); plt.close(fig)

# Fig 1: decode energy per token vs model size, at 512-token context
d = S[(S.kind == "decode") & (S.L == 512)].copy(); d["mJ_tok"] = 1000 * d.E_J / d.O
fig, ax = plt.subplots(figsize=(W1, W2))
for prec, g in d.groupby("prec"):
    g = g.sort_values("params_b")
    ax.plot(g.params_b, g.mJ_tok, color=PREC_C[prec], lw=1, alpha=0.5)
    for r in g.itertuples(): ax.plot(r.params_b, r.mJ_tok, FAM_M.get(r.family, "o"), color=PREC_C[prec])
    last = g.iloc[-1]; ax.annotate(prec, (last.params_b, last.mJ_tok), xytext=(4, 0), textcoords="offset points", color=PREC_C[prec], va="center")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("Parameters (billions)"); ax.set_ylabel("Decode energy (mJ/token)")
handles = [plt.Line2D([], [], marker=m, ls="", color="#555", label=f) for f, m in FAM_M.items() if f in set(d.family)]
ax.legend(handles=handles, loc="upper left", fontsize=7)
save(fig, "fig_decode_energy_vs_size")

# Fig 2: prefill energy per prompt token vs prompt length (4-bit)
p = S[(S.kind == "prefill") & (S.prec == "4bit")].copy(); p["mJ_tok"] = 1000 * p.E_J / p.L
fig, ax = plt.subplots(figsize=(W1, W2))
for v, g in p.groupby("variant"):
    g = g.sort_values("L"); fam = g.family.iloc[0]
    ax.plot(g.L, g.mJ_tok, marker=FAM_M.get(fam, "o"), color=FAM_C.get(fam, "#555"), alpha=0.35 + 0.65 * min(1, g.params_b.iloc[0] / 14))
    ax.annotate(f"{g.params_b.iloc[0]:g}B", (g.L.iloc[-1], g.mJ_tok.iloc[-1]), xytext=(3, 0), textcoords="offset points", fontsize=6, va="center")
ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xlabel("Prompt length (tokens)"); ax.set_ylabel("Prefill energy (mJ/prompt token)")
save(fig, "fig_prefill_energy_vs_length")

# Fig 3: where the energy goes (CPU / GPU / DRAM) for decode at 512 and prefill at 2048, 4-bit
comp = S[((S.kind == "decode") & (S.L == 512)) | ((S.kind == "prefill") & (S.L == 2048))]
comp = comp[comp.prec == "4bit"].sort_values(["kind", "params_b"])
fig, axs = plt.subplots(1, 2, figsize=(W1 * 1.9, W2), sharey=True)
for ax, (kind, g) in zip(axs, comp.groupby("kind")):
    tot = g[["E_cpu_J", "E_gpu_J", "E_dram_J"]].sum(axis=1); x = np.arange(len(g)); bottom = np.zeros(len(g))
    for col, lab, c in [("E_gpu_J", "GPU", "#0072B2"), ("E_cpu_J", "CPU", "#E69F00"), ("E_dram_J", "Memory (DRAM)", "#009E73")]:
        share = 100 * g[col].values / tot.values; ax.bar(x, share, bottom=bottom, color=c, edgecolor="white", linewidth=1, label=lab, width=0.7); bottom += share
    ax.set_xticks(x); ax.set_xticklabels([f"{v:g}B" for v in g.params_b], rotation=0); ax.set_title(f"{kind} ({'512-token context' if kind == 'decode' else '2,048-token prompt'})", fontsize=8)
axs[0].set_ylabel("Share of energy (%)"); axs[1].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=7)
save(fig, "fig_component_split")

# Fig 4: prompt-cache savings (4-bit)
if os.path.exists(f"{D}/C_summary.csv"):
    C = pd.read_csv(f"{D}/C_summary.csv")
    fig, ax = plt.subplots(figsize=(W1, W2))
    for (P, A), g in C.groupby(["P", "A"]):
        g = g.sort_values("params_b"); ax.plot(g.params_b, g.energy_ratio_uncached_over_cached, marker="o", label=f"prefix {P // 1024}K, +{A} new")
    ax.set_xscale("log"); ax.set_xlabel("Parameters (billions)"); ax.set_ylabel("Energy without / with cache (x)"); ax.legend(fontsize=6)
    save(fig, "fig_cache_savings")

# Fig 5: quality vs energy per correct answer
if os.path.exists(f"{D}/E_summary.csv"):
    E = pd.read_csv(f"{D}/E_summary.csv")
    he = pd.read_csv(f"{D}/humaneval_scores.csv").set_index("variant").pass_at_1 if os.path.exists(f"{D}/humaneval_scores.csv") else pd.Series(dtype=float)
    E.loc[E.ds == "humaneval", "acc"] = E.loc[E.ds == "humaneval", "variant"].map(he)
    E["J_per_correct"] = E.E_J / (E.acc * E.n)
    fig, axs = plt.subplots(1, 3, figsize=(W1 * 2, W2))
    for ax, ds in zip(axs, ["gsm8k", "mmlu", "humaneval"]):
        g = E[E.ds == ds]
        for r in g.itertuples():
            ax.plot(r.J_per_correct, 100 * r.acc, FAM_M.get(r.family, "o"), color=PREC_C.get(r.prec, "#555"))
            ax.annotate(f"{r.params_b:g}B", (r.J_per_correct, 100 * r.acc), xytext=(3, 2), textcoords="offset points", fontsize=6)
        ax.set_xscale("log"); ax.set_title({"gsm8k": "GSM8K", "mmlu": "MMLU", "humaneval": "HumanEval"}[ds], fontsize=8); ax.set_xlabel("Energy per correct answer (J)")
    axs[0].set_ylabel("Accuracy (%)")
    save(fig, "fig_quality_vs_energy")
# Fig 6: energy-quality trade-off per request class (measured), Pareto front, cloud reference and named picks
if os.path.exists(f"{D}/pareto_points.csv"):
    PP = pd.read_csv(f"{D}/pareto_points.csv"); PP = PP[PP["mode"] == "measured"]
    PK = pd.read_csv(f"{D}/pareto_picks.csv")
    panels = [("azure2024_chat", "Chat (Azure 2024)", "Quality (GSM8K+MMLU, %)"), ("azure2024_code", "Code completion (Azure 2024)", "HumanEval pass@1 (%)"),
              ("copilot2026", "Agent turns that fit (Copilot 2026)", "HumanEval pass@1 (%)")]
    LBL = {"min_energy_at_cloud_quality": "min energy at cloud quality", "max_quality": "max quality", "knee": "knee"}
    from matplotlib.ticker import LogLocator, NullFormatter, FuncFormatter
    fig, axs = plt.subplots(1, 3, figsize=(W1 * 2.1, W2 * 1.15)); fig.subplots_adjust(wspace=0.38)
    OFF = {"knee": (5, 2, "left"), "max_quality": (-5, -9, "right"), "min_energy_at_cloud_quality": (5, -14, "left")}
    for ax, (tr, title, ylab) in zip(axs, panels):
        g = PP[PP.trace == tr]
        if g.empty: continue
        loc = g[g.option != "cloud"]
        for b, c in ((4, PREC_C["4bit"]), (8, PREC_C["8bit"])):
            h = loc[loc.bits == b]; ax.plot(h.E, 100 * h.Q, "o", color=c, ms=3.5, label=f"{b}-bit on device", zorder=3)
        f = g[g.front2d].sort_values("E"); ax.step(f.E, 100 * f.Q, where="post", color="#333", lw=1, zorder=2, label="Pareto front")
        cl = g[g.option == "cloud"].iloc[0]; ax.plot(cl.E, 100 * cl.Q, "*", color="#000", ms=8, zorder=4, label="Cloud H100, 64 concurrent")
        ax.axhline(100 * cl.Q, color="#999", lw=0.6, ls="--", zorder=1)
        for r in PK[(PK.trace == tr) & PK.pick.isin(list(LBL))].itertuples():
            if r.option == "cloud": continue
            dx, dy, ha = OFF[r.pick]
            lx = np.log(g.E); frac = (np.log(r.E_J) - lx.min()) / np.ptp(lx)
            if frac > 0.6 and ha == "left": dx, dy, ha = -dx, dy - 10, "right"
            name = r.option.replace("-Instruct", "").replace("-it", "").replace("Qwen2.5-", "Qwen ")
            ax.plot(r.E_J, 100 * r.Q, "o", mfc="none", mec="#000", ms=6, mew=0.8, zorder=5)
            ax.annotate(f"{LBL[r.pick]}:\n{name}", (r.E_J, 100 * r.Q), xytext=(dx, dy), textcoords="offset points", fontsize=5.5, ha=ha, color="#222")
        ax.set_xscale("log"); ax.xaxis.set_minor_formatter(NullFormatter()); ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 3)))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}")); ax.set_title(title, fontsize=7.5); ax.set_xlabel("Energy per request (J)"); ax.set_ylabel(ylab, fontsize=7)
    h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=4, fontsize=6.5, bbox_to_anchor=(0.5, -0.13))
    save(fig, "fig_pareto")
print("figures written to", OUT)

# Fig 7: same model on both sides (Llama 3.1 8B): device decode energy per token vs cloud H100 energy per token by concurrency
LOAD = np.array([8, 16, 32, 64, 96, 128, 192, 256, 384, 512.]); JT = np.array([0.455, 0.263, 0.165, 0.119, 0.103, 0.095, 0.084, 0.077, 0.074, 0.070])
dd = S[(S.kind == "decode") & S.variant.str.contains("Llama-3.1-8B") & (S.L == 512)]
if len(dd):
    fig, ax = plt.subplots(figsize=(W1, W2 * 1.1))
    ax.fill_between(LOAD, 1.0 * JT, 2.4 * JT, color="#999", alpha=0.25, lw=0, label="Cloud H100, server boundary 1.0-2.4x GPU")
    ax.plot(LOAD, 1.8 * JT, color="#000", lw=1.5, label="Cloud H100, 1.8x GPU (central)")
    ax.plot([256], [1.4 * 1.72 * 0.077], "*", color="#000", ms=8, label="Fleet-calibrated (Google 2025 factors)")
    for r in dd.itertuples():
        j = r.E_J / r.O; c = PREC_C[r.prec]
        ax.axhspan(2.0 * j, 2.45 * j, color=c, alpha=0.18, lw=0)
        ax.axhline(j, color=c, lw=1, ls="--"); ax.axhline(2.23 * j, color=c, lw=1.5)
        ax.annotate(f"Mac, {r.prec}: chip (dashed), system (solid)", (LOAD[-1], 2.23 * j), xytext=(0, 3), textcoords="offset points", ha="right", fontsize=6, color=c)
    ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xlabel("Concurrent requests on the cloud GPU"); ax.set_ylabel("Energy per output token (J)")
    ax.legend(fontsize=5.5, loc="lower left")
    save(fig, "fig_breakeven_same_model")

# Fig 9: live replay, predicted vs measured energy per request
if os.path.exists(f"{D}/live_replay.csv"):
    LRp = pd.read_csv(f"{D}/live_replay.csv")
    fig, ax = plt.subplots(figsize=(W1, W1 * 0.8))
    TC = {"azure2024_chat": ("#0072B2", "Chat (Azure)"), "burstgpt": ("#56B4E9", "Chat (BurstGPT)"), "azure2024_code": ("#E69F00", "Code (Azure)"),
          "azure2024_code_prefix80": ("#D55E00", "Code, 80% cached prefix"), "copilot2026": ("#009E73", "Agent (Copilot)"),
          "tracelab_claude": ("#CC79A7", "Agent (Claude Code)"), "tracelab_codex": ("#000000", "Agent (Codex)")}
    for t, (c, lab) in TC.items():
        g = LRp[LRp.trace == t]; ax.plot(g.E_J, g.pred_E_J, "o", ms=2.2, color=c, alpha=0.7, label=lab)
    lo, hi = LRp[["E_J", "pred_E_J"]].min().min() * 0.8, LRp[["E_J", "pred_E_J"]].max().max() * 1.2
    ax.plot([lo, hi], [lo, hi], color="#555", lw=0.8, ls="--"); ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Measured energy per request (J)"); ax.set_ylabel("Predicted energy per request (J)"); ax.legend(fontsize=5.5, loc="upper left", markerscale=2)
    save(fig, "fig_live_replay")
