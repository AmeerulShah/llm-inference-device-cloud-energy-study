"""Equal-quality verdict per request class under each cloud scenario and both device boundaries (chip counters; marginal whole system, DEV_K).
Output: data/derived/verdict.csv  Usage: DEV_KS=1,1.8 python verdict.py <derived_dir> <trace files...>"""
import sys, os
import numpy as np, pandas as pd
D = sys.argv[1]; TR = sys.argv[2:]; sys.argv = [sys.argv[0], D]; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import policy as P
tr = pd.concat([P.load_trace(t, n=int(os.environ.get("NTRACE", 1500))) for t in TR], ignore_index=True)
tr["CachedTokens"] = tr.get("CachedTokens", 0); tr["CachedTokens"] = tr.CachedTokens.fillna(0).astype(int)
rows = []
for k in (float(x) for x in os.environ.get("DEV_KS", "1,1.8").split(",")):
    P.DEV_K = k
    for sc in ("h100_load8", "h100_load64", "h100_load256", "fleet_calibrated"):
        for name, g in tr.groupby("trace"):
            ec, em, ch, qc, qm = [], [], [], [], []
            for r in g.itertuples():
                L, O, cc = int(r.ContextTokens), int(r.GeneratedTokens), int(r.CachedTokens)
                a = P.decide("always_cloud", r.task, L, O, cc, sc, None); b = P.decide("energy_aware_matched", r.task, L, O, cc, sc, None)
                ec.append(a[1]); em.append(b[1]); ch.append(b[0]); qc.append(a[3]); qm.append(b[3])
            ec, em = np.array(ec), np.array(em); rng = np.random.default_rng(1)
            boot = [100 * (1 - em[i].sum() / ec[i].sum()) for i in (rng.integers(0, len(ec), len(ec)) for _ in range(500))]
            loc = [x for x in ch if x != "cloud"]
            rows.append(dict(qtol=P.QTOL, dev_k=k, cloud=sc, trace=name, task=g.task.iloc[0], n=len(g), cloud_kWh_per_1k=ec.mean() * 1000 / 3.6e6, matched_kWh_per_1k=em.mean() * 1000 / 3.6e6,
                             saving_pct=100 * (1 - em.sum() / ec.sum()), saving_lo=np.quantile(boot, 0.025), saving_hi=np.quantile(boot, 0.975),
                             local_pct=100 * len(loc) / len(ch), main_local=(pd.Series(loc).value_counts().index[0] if loc else ""), quality_cloud=np.mean(qc), quality_matched=np.mean(qm)))
R = pd.DataFrame(rows); R.to_csv(f"{D}/verdict{'' if P.QTOL == 0 else f'_qtol{P.QTOL:g}'}.csv", index=False)
print(R.pivot_table(index=["trace"], columns=["dev_k", "cloud"], values="saving_pct").round(1).to_string())
