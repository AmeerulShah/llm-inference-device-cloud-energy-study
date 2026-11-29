"""Full-trace statistics (chunked): requests, token medians, share that fits on-device context limits, cached share."""
import sys, os, glob
import numpy as np, pandas as pd
src, out = sys.argv[1], sys.argv[2]
rows = []
for f in sorted(glob.glob(f"{src}/*.csv.gz")):
    acc = {}
    for ch in pd.read_csv(f, chunksize=2_000_000, usecols=["trace", "task", "prompt", "cached", "output"]):
        for tr, g in ch.groupby("trace"):
            a = acc.setdefault(tr, dict(task=g.task.iloc[0], n=0, prompt=0, cached=0, output=0, f32=0, f8=0, ps=[], os_=[]))
            tot = g.prompt + g.output
            a["n"] += len(g); a["prompt"] += g.prompt.sum(); a["cached"] += g.cached.sum(); a["output"] += g.output.sum()
            a["f32"] += (tot <= 32768).sum(); a["f8"] += (tot <= 8192).sum()
            a["ps"].append(g.prompt.sample(n=min(20000, len(g)), random_state=1)); a["os_"].append(g.output.sample(n=min(20000, len(g)), random_state=1))
    for tr, a in acc.items():
        ps, os_ = pd.concat(a["ps"]), pd.concat(a["os_"])
        rows.append(dict(trace=tr, task=a["task"], requests=a["n"], median_prompt=int(ps.median()), p90_prompt=int(ps.quantile(.9)), median_output=int(os_.median()),
                         fits_32k_pct=round(100 * a["f32"] / a["n"], 1), fits_8k_pct=round(100 * a["f8"] / a["n"], 1),
                         cached_share_pct=round(100 * a["cached"] / max(a["prompt"], 1), 1), output_share_of_tokens_pct=round(100 * a["output"] / (a["prompt"] + a["output"]), 2)))
T = pd.DataFrame(rows); T.to_csv(out, index=False); print(T.to_string())
