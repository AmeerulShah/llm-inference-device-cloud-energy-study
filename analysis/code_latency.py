"""Code completion is interactive. Checks the device-vs-cloud verdict for the Azure 2024 code trace under latency targets (0.5-15 s)
and editor prefix reuse (share of the prompt already in the prompt cache: 0-90%; the trace has no cache field, so this is a sweep).
Output: data/derived/code_latency.csv  Usage: python code_latency.py <derived_dir> <azure2024_code trace> <raw_dir>"""
import sys, os, glob
import numpy as np, pandas as pd
D, TRF, RAW = sys.argv[1:4]; sys.argv = [sys.argv[0], D]; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import policy as P
DONE = {os.path.basename(f)[:-5] for f in glob.glob(f"{RAW}/*.done")}
tr = P.load_trace(TRF, n=int(os.environ.get("NTRACE", 2000)))
cq = P.cloud_q("h100_load64", "code"); rows = []
for share in (0, 0.5, 0.8, 0.9):
    c = (tr.ContextTokens * share).astype(int)
    cl = np.array([P.cloud("h100_load64", L, O, k, "code") for L, O, k in zip(tr.ContextTokens, tr.GeneratedTokens, c)])
    for slo in (0.5, 1.0, 2.0, 15.0):
        best = None
        for v in P.LOC:
            if v not in DONE or P.LOC[v]["bits"] not in (4, 8) or np.isnan(P.qual(v, "code")) or P.qual(v, "code") < cq - 1e-9: continue
            if (tr.ContextTokens + tr.GeneratedTokens).max() > P.LOC[v]["maxL"]: continue  # must hold every sampled request
            et = np.array([P.local(v, L, O, k) for L, O, k in zip(tr.ContextTokens, tr.GeneratedTokens, c)])
            p90 = np.quantile(et[:, 1], 0.9)
            if p90 <= slo and (best is None or et[:, 0].mean() < best[1]): best = (v, et[:, 0].mean(), np.median(et[:, 1]), p90)
        rows.append(dict(prefix_cached_share=share, slo_p90_s=slo, device_pick=best[0] if best else "none",
                         device_J=best[1] if best else np.nan, device_median_s=best[2] if best else np.nan, device_p90_s=best[3] if best else np.nan,
                         cloud_J=cl[:, 0].mean(), cloud_median_s=np.median(cl[:, 1]), saving_pct=100 * (1 - best[1] / cl[:, 0].mean()) if best else np.nan))
R = pd.DataFrame(rows); R["dev_k"] = P.DEV_K; R.to_csv(f"{D}/code_latency{'' if P.DEV_K == 1 else '_system'}.csv", index=False); print(R.round(2).to_string())
