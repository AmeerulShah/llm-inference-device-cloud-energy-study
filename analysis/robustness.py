"""Monte Carlo robustness of the device-vs-cloud verdict (in the style of the sensitivity analyses in accepted SUSCOM papers).
For each request class (trace), the equal-quality policy is evaluated under N random draws of the uncertain cloud-side inputs:
  cloud load (concurrent requests on one H100, log-uniform 8..512, energy per output token interpolated from ML.ENERGY measurements),
  server boundary factor U(1.0, 2.4), prompt-token prefill cost U(0.0015, 0.006) J per billion active parameters, cached-token fraction U(0.05, 0.2),
  network energy U(0.02, 0.10) kWh/GB, device boundary factor (DEV_K_RANGE). The cloud picks the lowest-energy measured model meeting the quality floor.
Outputs per trace: share of draws in which running on the device saves energy, median and 5-95% saving, and the break-even cloud load.
Usage: python robustness.py <derived_dir> <trace files...>"""
import sys, os, json
import numpy as np, pandas as pd
D = sys.argv[1]; TR = sys.argv[2:]
sys.argv = [sys.argv[0], D]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import policy as P

def request_tables(tr, qmin):
    """Per request: energy, latency, quality of every feasible local variant (independent of the cloud draw)."""
    rows = []
    for r in tr.itertuples():
        L, O, c, task = int(r.ContextTokens), int(r.GeneratedTokens), int(r.CachedTokens), r.task
        opts = []
        for v, m in P.LOC.items():
            if L <= m["maxL"]:
                q = P.qual(v, task)
                if np.isnan(q): continue
                e, t = P.local(v, L, O, c); opts.append((e, t, q))
        rows.append((L, O, c, task, opts))
    return rows

def evaluate(rows, draw, cloud_q):
    P.E_IN_PER_B, P.CACHE_FRAC, P.NET_J_PER_TOKEN = draw["ein"], draw["cf"], 4 / 1e9 * draw["net_kwh_gb"] * 3.6e6
    sc = dict(load=draw["load"], boundary=draw["boundary"], util=1.0)
    E_cloud = E_pol = 0.0; local_n = 0
    for L, O, c, task, opts in rows:
        cq = cloud_q[task]
        co = [P.cloud_option(m, sc, L, O, c) for m in P.CURVE if P.cloud_quality(m, task) >= cq - 1e-9]
        ce, ct = min(co)
        ok = [draw["dev_k"] * e for (e, t, q) in opts if t <= P.SLO[task]["t"] and q >= cq - 1e-9]
        best = min(ok) if ok else np.inf
        E_cloud += ce
        if best < ce: E_pol += best; local_n += 1
        else: E_pol += ce
    return E_cloud, E_pol, local_n / len(rows)

if __name__ == "__main__":
    N = int(os.environ.get("NDRAW", 300)); rng = np.random.default_rng(42)
    KLO, KHI = (float(x) for x in os.environ.get("DEV_K_RANGE", "1,1").split(","))  # device boundary factor drawn per scenario; 1,1 = chip counters only
    tr = pd.concat([P.load_trace(t, n=int(os.environ.get("NTRACE", 1500))) for t in TR], ignore_index=True)
    if "CachedTokens" not in tr: tr["CachedTokens"] = 0
    tr["CachedTokens"] = tr["CachedTokens"].fillna(0)
    ref = next((v for v in ("Meta-Llama-3.1-8B-Instruct-8bit", "Meta-Llama-3.1-8B-Instruct-4bit") if v in P.LOC), None)
    cloud_q = {t: P.qual(ref, t) for t in ("chat", "code", "agent")}
    draws = [dict(load=float(np.exp(rng.uniform(np.log(8), np.log(512)))), boundary=rng.uniform(1.0, 2.4), ein=rng.uniform(0.0015, 0.006),
                  cf=rng.uniform(0.05, 0.2), net_kwh_gb=rng.uniform(0.02, 0.10),
                  dev_k=rng.uniform(KLO, KHI)) for _ in range(N)]
    out = []
    for name, g in tr.groupby("trace"):
        rows = request_tables(g, None); res = []
        for d in draws:
            ec, ep, lf = evaluate(rows, d, cloud_q); res.append(dict(load=d["load"], saving=1 - ep / ec, local=lf))
        R = pd.DataFrame(res)
        # break-even load: smallest load at which the median saving over draws near that load drops below 1%
        R["lb"] = pd.cut(np.log2(R.load), bins=np.arange(3, 9.5, 0.5))
        bl = R.groupby("lb", observed=True).saving.median()
        be = next((2 ** iv.left for iv, s in bl.items() if s < 0.01), None)
        out.append(dict(trace=name, task=g.task.iloc[0], n=len(g), draws=N, p_device_saves=float((R.saving > 0.01).mean()),
                        saving_median=float(R.saving.median()), saving_p5=float(R.saving.quantile(.05)), saving_p95=float(R.saving.quantile(.95)),
                        local_share_median=float(R.local.median()), breakeven_load=be))
    O = pd.DataFrame(out); O["dev_k_range"] = f"{KLO}-{KHI}"
    O.to_csv(f"{D}/robustness{'' if KHI == 1 else '_system'}.csv", index=False); print(O.round(3).to_string())
