"""Block F live replay: predicted (analysis/policy.py fits, chip counters) vs measured energy and time per request on the Mac.
Measured output is capped at O_CAP=2048 tokens; predictions are recomputed for the replayed (L, O, cached) so the comparison is like for like.
Output: data/derived/live_replay.csv (per request-variant), live_replay_summary.csv. Usage: python live_replay.py <derived_dir> <blockF.jsonl>"""
import sys, os, json
import numpy as np, pandas as pd
D, F = sys.argv[1], sys.argv[2]; sys.argv = [sys.argv[0], D]; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import policy as P
rows = [json.loads(l) for l in open(F)]
m = pd.DataFrame([r for r in rows if r.get("req_id") is not None and "error" not in r and r.get("kind") != "idle"])
m["trace"] = m.req_id.map(pd.read_csv(f"{D}/f_requests.csv").drop_duplicates("req_id").set_index("req_id").trace)  # trace label from the request list
m["E_J"] = m.energy_mj.apply(lambda e: sum(e[k] for k in ("cpu", "gpu", "dram", "ane")) / 1000)
idle = {r["variant"]: sum(r["energy_mj"][k] for k in ("cpu", "gpu", "dram", "ane")) / 1000 / r["wall_s"] for r in rows if r.get("kind") == "idle"}
pred = [P.local(r.variant, r.L, r.gen_tokens, r.cached) if r.variant in P.LOC else (np.nan, np.nan) for r in m.itertuples()]
m["pred_E_J"] = [p[0] for p in pred]; m["pred_T_s"] = [p[1] for p in pred]
m["E_err"] = m.pred_E_J / m.E_J - 1; m["T_err"] = m.pred_T_s / m.wall_s - 1
# Physics model (analysis/energy_physics.py) refitted with the whole model held out, applied to each replayed request (dense models only)
import energy_physics as XP
XP.CFG = os.path.join(os.path.dirname(os.path.abspath(D)), "model_configs")
SA = pd.read_csv(f"{D}/A_summary.csv"); base = lambda v: v.rsplit("-", 1)[0]; FITS = {}
def phys_pred(v, L, O, c):
    if not XP.has_cfg(v): return np.nan
    if base(v) not in FITS:
        dec, pre, _ = XP.build(SA[SA.variant.map(base) != base(v)]); FITS[base(v)] = (XP.fit(dec, 2), XP.fit(pre, 2))
    cd, cp = FITS[base(v)]; a = XP.arch(v); b = P.LOC[v]["bits"]
    fp = lambda x: np.array(XP.feats_prefill(a, b, int(x))) if x > 0 else np.zeros(4)
    return P.DEV_K * float(cp @ fp(L) - (cp @ fp(c) if c else 0) + O * (cd @ np.array(XP.feats_decode(a, b, int(L + O / 2)))))
m["phys_E_J"] = [phys_pred(r.variant, r.L, r.gen_tokens, r.cached) for r in m.itertuples()]; m["phys_err"] = m.phys_E_J / m.E_J - 1
m.drop(columns=["energy_mj", "sys", "temp", "therm"], errors="ignore").to_csv(f"{D}/live_replay.csv", index=False)
def summ(g): return pd.Series(dict(n=len(g), Phys_MAPE=100 * g.phys_err.abs().mean(), E_MAPE=100 * g.E_err.abs().mean(), E_bias=100 * (g.pred_E_J.sum() / g.E_J.sum() - 1), T_MAPE=100 * g.T_err.abs().mean(), T_bias=100 * (g.pred_T_s.sum() / g.wall_s.sum() - 1)))
S = pd.concat([m.groupby("variant").apply(summ), m.groupby("trace").apply(summ), pd.DataFrame({"all": summ(m)}).T])
S.to_csv(f"{D}/live_replay_summary.csv"); pd.set_option("display.width", 200); print(S.round(1).to_string())

# Policy totals on the replayed requests: measured device energy where the policy chose a local variant, modelled cloud energy otherwise
# (cloud = h100_load64, the export's scenario). Compares measured vs predicted policy savings, at chip level and x DEV_K (whole system).
FR = pd.read_csv(f"{D}/f_requests.csv")
meas = m.groupby(["req_id", "variant"]).agg(E_meas=("E_J", "mean"), O_rep=("gen_tokens", "mean")).reset_index().rename(columns={"variant": "choice"})
X = FR.merge(meas, on=["req_id", "choice"], how="left")
X["E_cloud"] = [P.cloud("h100_load64", r.L, r.O, r.cached, r.task)[0] for r in X.itertuples()]
X["O_eff"] = np.where(X.O > 2048, 2048, X.O)
ok = X.groupby("req_id").apply(lambda g: g[g.choice != "cloud"].E_meas.notna().all()).loc[lambda s: s].index  # requests fully replayed
X = X[X.req_id.isin(ok)].copy()
X["E_pred_dev"] = [P.local(r.choice, r.L, r.O_eff, r.cached)[0] if r.choice != "cloud" else np.nan for r in X.itertuples()]
out = []
for k in (1.0, float(os.environ.get("DEV_K_SYS", 2.23))):
    for pol, g in X.groupby("policy"):
        cl = g.choice == "cloud"
        Em = np.where(cl, g.E_cloud, k * g.E_meas).sum(); Ep = np.where(cl, g.E_cloud, k * g.E_pred_dev).sum()
        out.append(dict(dev_k=k, policy=pol, n_requests=len(g), local_pct=100 * (~cl).mean(), E_measured_J=Em, E_predicted_J=Ep))
O = pd.DataFrame(out)
for k in O.dev_k.unique():
    base = O[(O.dev_k == k) & (O.policy == "always_cloud")].E_measured_J.iloc[0]
    O.loc[O.dev_k == k, "saving_vs_cloud_measured_pct"] = 100 * (1 - O[O.dev_k == k].E_measured_J / base)
    O.loc[O.dev_k == k, "saving_vs_cloud_predicted_pct"] = 100 * (1 - O[O.dev_k == k].E_predicted_J / base)
O.to_csv(f"{D}/live_replay_policies.csv", index=False); print(O.round(1).to_string())
