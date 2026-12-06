"""Load-aware placement vs device-first and cloud-only deployment (Table 7).
Usage: python analysis/device_first.py data/derived data/derived/devfirst.csv data/traces/reduced/*.csv.gz
Device energy at the whole-system boundary (DEV_K = 2.23); 1,500 requests per trace."""
import sys, numpy as np, pandas as pd
derived, out, traces = sys.argv[1], sys.argv[2], sys.argv[3:]
sys.argv = [sys.argv[0], derived]; sys.path.insert(0, 'analysis')
import policy as P
tr = pd.concat([P.load_trace(t, n=1500) for t in traces], ignore_index=True)
tr["CachedTokens"] = tr.get("CachedTokens", 0); tr["CachedTokens"] = tr.CachedTokens.fillna(0).astype(int)

def devfirst(task, L, O, cc, sc):
    """Serve on the device whenever a variant fits, meets the quality floor and the latency target."""
    feas = [v for v in P.LOC if L <= P.LOC[v]["maxL"] and not np.isnan(P.qual(v, task))]
    cq = P.cloud_q(sc, task); ce, ct = P.cloud(sc, L, O, cc, task, cq - P.QTOL)
    ok = []
    for v in feas:
        e, t = P.local(v, L, O, cc)
        if t <= P.SLO[task]["t"] and P.qual(v, task) >= cq - P.QTOL - 1e-9: ok.append((v, e))
    return min(ok, key=lambda x: x[1]) if ok else ("cloud", ce)

rows = []; P.DEV_K = 2.23
for sc in ("h100_load8", "h100_load64", "h100_load256", "fleet_calibrated"):
    for name, g in tr.groupby("trace"):
        ed, em, ec, dl = [], [], [], 0
        for r in g.itertuples():
            L, O, cc = int(r.ContextTokens), int(r.GeneratedTokens), int(r.CachedTokens)
            d = devfirst(r.task, L, O, cc, sc)
            b = P.decide("energy_aware_matched", r.task, L, O, cc, sc, None)
            a = P.decide("always_cloud", r.task, L, O, cc, sc, None)
            ed.append(d[1]); em.append(b[1]); ec.append(a[1]); dl += d[0] != "cloud"
        ed, em, ec = map(np.array, (ed, em, ec))
        rows.append(dict(cloud=sc, trace=name, n=len(g), devfirst_local_pct=100*dl/len(g),
                         save_vs_devfirst=100*(1-em.sum()/ed.sum()), save_vs_cloud=100*(1-em.sum()/ec.sum())))
R = pd.DataFrame(rows); R.to_csv(out, index=False); print(R.round(1).to_string())
