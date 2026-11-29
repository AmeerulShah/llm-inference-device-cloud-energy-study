"""For which requests? Break-even cloud load as a function of prompt length and output length.
For each prompt/output length, the lowest-energy device variant that matches the cloud reference quality and fits in memory is compared with the
lowest-energy cloud model meeting the same quality (policy.cloud_option: ML.ENERGY curves x boundary 1.8, fixed prefill cost per prompt token, network);
the break-even is the H100 concurrency at which they are equal.
The device wins whenever the cloud GPU would serve fewer concurrent requests than this number. Chip and whole-system (DEV_K) boundaries.
Output: data/derived/request_map.csv, paper/figs/fig_request_map.(pdf|png)"""
import sys, os
import numpy as np, pandas as pd
D = sys.argv[1]; OUT = sys.argv[2] if len(sys.argv) > 2 else "paper/figs"; sys.argv = [sys.argv[0], D]; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import policy as P
grid = np.exp(np.linspace(np.log(8), np.log(512), 300))
def cloud_E(load, L, O, task):
    fl = P.cloud_q("h100_load64", task)
    return min(P.cloud_option(m, dict(load=load, boundary=1.8, util=1.0), L, O)[0] for m in P.CURVE if P.cloud_quality(m, task) >= fl - 1e-9)
def breakeven(e_dev, L, O, task):
    ce = np.array([cloud_E(x, L, O, task) for x in grid])
    if e_dev > ce[0]: return 8.0  # device above the cloud at the lowest measured load (8): reported as <=8
    if e_dev < ce[-1]: return 512.0
    return float(grid[np.argmax(ce < e_dev)])
Ls = [128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768]; Os = [8, 16, 32, 64, 128, 256, 512, 1024]
rows = []
for task in ("chat", "code"):
    fl = P.cloud_q("h100_load64", task)
    cands = [v for v in P.LOC if not np.isnan(P.qual(v, task)) and P.qual(v, task) >= fl - 1e-9]
    for k in (1.0, 2.23):
        for L in Ls:
            for O in Os:
                fit = [v for v in cands if L + O <= P.LOC[v]["maxL"]]
                if not fit: rows.append(dict(task=task, variant="none", dev_k=k, L=L, O=O, device_J=np.nan, breakeven_load=np.nan)); continue
                v = min(fit, key=lambda v: P.local(v, L, O)[0]); e = k * P.local(v, L, O)[0] / P.DEV_K
                rows.append(dict(task=task, variant=v, dev_k=k, L=L, O=O, device_J=e, breakeven_load=breakeven(e, L, O, task)))
R = pd.DataFrame(rows); R.to_csv(f"{D}/request_map.csv", index=False)
print(R.pivot_table(index=["task", "dev_k", "L"], columns="O", values="breakeven_load").round(0).to_string()); print(R.groupby(["task", "dev_k"]).variant.value_counts())
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
plt.rcParams.update({"font.size": 7, "figure.dpi": 200, "savefig.bbox": "tight"})
fig, axs = plt.subplots(2, 2, figsize=(6.8, 4.6), sharex=True, sharey=True)
for i, task in enumerate(("chat", "code")):
    for j, k in enumerate((1.0, 2.23)):
        ax = axs[i, j]; M = R[(R.task == task) & (R.dev_k == k)].pivot(index="L", columns="O", values="breakeven_load")
        im = ax.imshow(M.values, origin="lower", cmap="Blues", norm=LogNorm(8, 512), aspect="auto")
        for a in range(M.shape[0]):
            for b in range(M.shape[1]):
                x = M.values[a, b]; ax.text(b, a, "–" if np.isnan(x) else ("≤8" if x <= 8 else (">512" if x >= 512 else f"{x:.0f}")), ha="center", va="center", fontsize=5.5, color="white" if x > 40 else "#222")
        ax.set_xticks(range(len(Os))); ax.set_xticklabels(Os); ax.set_yticks(range(len(Ls))); ax.set_yticklabels(Ls)
        ax.set_title(f"{'Chat' if task == 'chat' else 'Code'}, {'chip counters' if k == 1 else 'whole system (x2.23, measured)'}", fontsize=7)
        if i == 1: ax.set_xlabel("Output tokens")
        if j == 0: ax.set_ylabel("Prompt tokens")
fig.colorbar(im, ax=axs, shrink=0.8, label="Break-even cloud concurrency (device wins below)")
os.makedirs(OUT, exist_ok=True); fig.savefig(f"{OUT}/fig_request_map.pdf"); fig.savefig(f"{OUT}/fig_request_map.png")
