"""Placement results using ONLY measured quantities.
Device: Apple on-chip energy counters (DEV_K = 1, no whole-system factor).
Cloud: ML.ENERGY measured GPU energy per output token at each concurrency (boundary = 1, util = 1),
no estimated prefill add-on (E_IN_PER_B = 0: ML.ENERGY per-token energy already includes the prefill of its own chat workload)
and no estimated network energy. Loads 8 / 64 / 256 = the measured range.
Usage: python analysis/measured_only.py data/derived data/derived/measured_only.csv data/traces/reduced/*.csv.gz
"""
import os, sys, numpy as np, pandas as pd
derived, out, traces = sys.argv[1], sys.argv[2], sys.argv[3:]
os.environ['E_IN_PER_B'] = '0'
sys.argv = [sys.argv[0], derived]; sys.path.insert(0, 'analysis')
import policy as P
P.NET_J_PER_TOKEN = 0.0
P.E_IN_PER_B = 0.0
P.DEV_K = 1.0
P.CLOUD.update({f'gpu_load{n}': dict(load=n, boundary=1.0, util=1.0) for n in (8, 64, 256)})
tr = pd.concat([P.load_trace(t, n=1500) for t in traces], ignore_index=True)
tr['CachedTokens'] = tr.get('CachedTokens', 0); tr['CachedTokens'] = tr.CachedTokens.fillna(0).astype(int)
def devfirst(task, L, O, cc, sc):
    feas = [v for v in P.LOC if L <= P.LOC[v]['maxL'] and not np.isnan(P.qual(v, task))]
    cq = P.cloud_q(sc, task); ce, ct = P.cloud(sc, L, O, cc, task, cq - P.QTOL)
    ok = []
    for v in feas:
        e, t = P.local(v, L, O, cc)
        if t <= P.SLO[task]['t'] and P.qual(v, task) >= cq - P.QTOL - 1e-9: ok.append((v, e))
    return min(ok, key=lambda x: x[1]) if ok else ('cloud', ce)
rows = []
for sc in ('gpu_load8', 'gpu_load64', 'gpu_load256'):
    for name, g in tr.groupby('trace'):
        ed, em, ec, dl, ml = [], [], [], 0, 0
        for r in g.itertuples():
            L, O, cc = int(r.ContextTokens), int(r.GeneratedTokens), int(r.CachedTokens)
            d = devfirst(r.task, L, O, cc, sc)
            b = P.decide('energy_aware_matched', r.task, L, O, cc, sc, None)
            a = P.decide('always_cloud', r.task, L, O, cc, sc, None)
            ed.append(d[1]); em.append(b[1]); ec.append(a[1]); dl += d[0] != 'cloud'; ml += b[0] != 'cloud'
        ed, em, ec = map(np.array, (ed, em, ec))
        rows.append(dict(cloud=sc, trace=name, n=len(g), devfirst_local_pct=100*dl/len(g), rule_local_pct=100*ml/len(g),
                         save_vs_devfirst=100*(1-em.sum()/ed.sum()), save_vs_cloud=100*(1-em.sum()/ec.sum())))
R = pd.DataFrame(rows); R.to_csv(out, index=False); print(R.round(1).to_string())
