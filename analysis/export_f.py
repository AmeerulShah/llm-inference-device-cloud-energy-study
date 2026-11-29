"""Requests for block F (live replay on the Mac): 50 real requests per trace, with the choice of every policy (cloud reference h100_load64),
plus 40 code-completion requests replayed with editor prefix reuse (80% of the prompt cached) to check analysis/code_latency.py live.
Writes data/derived/f_requests.csv.  Usage: python export_f.py <derived_dir> <trace files...>"""
import sys, os
import numpy as np, pandas as pd
D = sys.argv[1]; TR = sys.argv[2:]; sys.argv = [sys.argv[0], D]; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import policy as P
tr = pd.concat([P.load_trace(t, n=2000) for t in TR], ignore_index=True)
tr["CachedTokens"] = tr.get("CachedTokens", 0); tr["CachedTokens"] = tr.CachedTokens.fillna(0).astype(int)
default = max((v for v in P.LOC if P.LOC[v]["bits"] == 4), key=lambda v: P.LOC[v]["params_b"])
POL = ["always_cloud", f"fixed:{default}", "smallest", "best_local", "threshold", "energy_aware", "energy_aware_matched"]
QMIN = dict(chat=0.45, code=0.40, agent=0.40)
smp = pd.concat([g.sample(n=min(50, len(g)), random_state=11) for _, g in tr.groupby("trace")]).reset_index(drop=True)  # (groupby.apply dropped the trace column in pandas 3)
code = tr[tr.trace == "azure2024_code"].sample(n=40, random_state=12).copy(); code["CachedTokens"] = (0.8 * code.ContextTokens).astype(int); code["trace"] = "azure2024_code_prefix80"
smp = pd.concat([smp, code], ignore_index=True)
out = []
for i, r in enumerate(smp.itertuples()):
    for p in POL:
        v, e, t, q = P.decide(p, r.task, int(r.ContextTokens), int(r.GeneratedTokens), int(r.CachedTokens), "h100_load64", QMIN)
        out.append(dict(req_id=i, trace=r.trace, task=r.task, L=int(r.ContextTokens), O=int(r.GeneratedTokens), cached=int(r.CachedTokens), policy=p, choice=v, pred_E_J=e, pred_T_s=t, quality=q))
F = pd.DataFrame(out); F.to_csv(f"{D}/f_requests{os.environ.get('F_SUFFIX', '')}.csv", index=False)
loc = F[F.choice != "cloud"].drop_duplicates(["req_id", "choice"])
print("rows", len(F), "local (request, variant) pairs", len(loc)); print(loc.groupby("choice").agg(n=("req_id", "size"), L_sum=("L", "sum"), O_sum=("O", "sum"), T_pred_s=("pred_T_s", "sum")).round(0).to_string())
print("predicted replay time (h):", round(loc.pred_T_s.sum() / 3600, 2))
