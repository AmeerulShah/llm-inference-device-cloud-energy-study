"""Energy-latency-quality trade-off per request class, and whether the physics model picks the right configurations without measuring them.
For each class (a real trace), every finished on-device variant (4/8-bit, quality measured) and the cloud reference give one point:
  mean energy per request (J), mean latency per request (s), quality (chat: mean of GSM8K and MMLU accuracy; code/agent: HumanEval pass@1).
Outputs (data/derived):
  pareto_points.csv     every point, measured and predicted (physics model refitted with the whole model held out, all precisions; HOLDOUT=variant for the looser split), with Pareto membership and energy-delay product
  pareto_picks.csv      named picks per class: min energy at cloud quality, max quality, knee, min energy-delay product; plus random-choice baselines
  pareto_selection.csv  precision/recall of the predicted Pareto set against the measured one, and the energy regret of each predicted pick
Usage: python pareto.py <derived_dir> <model_configs_dir> <raw_dir> <trace files...>"""
import sys, os, glob
import numpy as np, pandas as pd
D, CFG, RAW = sys.argv[1:4]; TR = sys.argv[4:]
sys.argv = [sys.argv[0], D]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import policy as P
import energy_physics as X
X.CFG = CFG

DONE = {os.path.basename(f)[:-5] for f in glob.glob(f"{RAW}/*.done")}
VARS = [v for v in P.LOC if v in DONE and P.LOC[v]["bits"] in (4, 8) and X.has_cfg(v)]  # MoE handled in moe.py
SC = "h100_load64"  # cloud reference: ML.ENERGY Llama 3.1 8B on H100 at 64 concurrent requests (sensitivity in robustness.py)
N = int(os.environ.get("NTRACE", 1000))

# --- physics model, refitted leaving each variant out (energy and time) ---
S = pd.read_csv(f"{D}/A_summary.csv"); dec, pre, _ = X.build(S)
HOLD = os.environ.get("HOLDOUT", "model")  # "model": all precisions of the model held out (strict); "variant": only this variant
base = lambda v: v.rsplit("-", 1)[0]
def fits(excl):
    out = (lambda v: base(v) == base(excl)) if HOLD == "model" else (lambda v: v == excl)
    d = [r for r in dec if not out(r[0])]; p = [r for r in pre if not out(r[0])]
    return dict(dE=X.fit(d, 2), dT=X.fit(d, 3), pE=X.fit(p, 2), pT=X.fit(p, 3))
LOVO = {v: fits(v) for v in VARS}
BITS = {v: P.LOC[v]["bits"] for v in VARS}; ARCH = {v: X.arch(v) for v in VARS}

def predicted(v, L, O, c):
    f, a, b = LOVO[v], ARCH[v], BITS[v]
    fp = lambda x: np.array(X.feats_prefill(a, b, int(x))) if x > 0 else np.zeros(4)
    fd = np.array(X.feats_decode(a, b, int(L + O / 2)))
    e = f["pE"] @ fp(L) - (f["pE"] @ fp(c) if c else 0) + O * (f["dE"] @ fd)
    t = f["pT"] @ fp(L) - (f["pT"] @ fp(c) if c else 0) + O * (f["dT"] @ fd)
    return max(e, 0), max(t, 0)

def pareto(df, cols=("E", "T", "Q")):
    """Non-dominated points: lower E, lower T, higher Q."""
    s = np.c_[df[cols[0]], df[cols[1]], -df[cols[2]]] if len(cols) == 3 else np.c_[df[cols[0]], -df[cols[1]]]
    keep = []
    for i in range(len(s)):
        dom = np.all(s <= s[i], axis=1) & np.any(s < s[i], axis=1)
        keep.append(not dom.any())
    return np.array(keep)

def knee(df):
    """Pareto point farthest from the line joining the two extremes of the energy-quality front (log energy, normalised)."""
    f = df[df.front2d].sort_values("E")
    if len(f) < 3: return f.index[0]
    x = np.log(f.E.values); y = f.Q.values
    x = (x - x.min()) / (np.ptp(x) or 1); y = (y - y.min()) / (np.ptp(y) or 1)
    p0, p1 = np.array([x[0], y[0]]), np.array([x[-1], y[-1]])
    dist = [abs((p1 - p0)[0] * (p0[1] - b) - (p1 - p0)[1] * (p0[0] - a)) / np.linalg.norm(p1 - p0) for a, b in zip(x, y)]
    return f.index[int(np.argmax(dist))]

def points(g, task, mode):
    rows = []
    for v in VARS:
        q = P.qual(v, task)
        if task == "chat" and not {"gsm8k", "mmlu"} <= set(P.Q[(P.Q.variant == v) & P.Q.acc.notna()].ds): continue  # both chat benchmarks required
        if np.isnan(q) or g.ContextTokens.add(g.GeneratedTokens).max() > P.LOC[v]["maxL"]: continue
        et = [(P.local(v, L, O, c) if mode == "measured" else predicted(v, L, O, c)) for L, O, c in zip(g.ContextTokens, g.GeneratedTokens, g.CachedTokens)]
        E, T = np.mean([e for e, _ in et]), np.mean([t for _, t in et])
        rows.append(dict(option=v, E=E, T=T, Q=q, bits=BITS[v]))
    ce = [P.cloud(SC, L, O, c, task) for L, O, c in zip(g.ContextTokens, g.GeneratedTokens, g.CachedTokens)]
    rows.append(dict(option="cloud", E=np.mean([e for e, _ in ce]), T=np.mean([t for _, t in ce]), Q=P.cloud_q(SC, task), bits=16))
    df = pd.DataFrame(rows); df["EDP"] = df.E * df["T"]
    df["front3d"] = pareto(df); df["front2d"] = pareto(df, ("E", "Q"))
    return df

def picks(df, task):
    loc = df[df.option != "cloud"]; cq = float(df.loc[df.option == "cloud", "Q"].iloc[0])
    ok = loc[(loc.Q >= cq - 1e-9) & (loc["T"] <= P.SLO[task]["t"])]
    return {"min_energy_at_cloud_quality": ok.E.idxmin() if len(ok) else df.index[df.option == "cloud"][0],
            "max_quality": loc.Q.idxmax(), "knee": knee(df), "min_EDP": loc.EDP.idxmin()}

if __name__ == "__main__":
    tr = pd.concat([P.load_trace(t, n=N) for t in TR], ignore_index=True)
    if "CachedTokens" not in tr: tr["CachedTokens"] = 0
    tr["CachedTokens"] = tr["CachedTokens"].fillna(0).astype(int)
    allp, allk, alls = [], [], []
    for name, g in tr.groupby("trace"):
        task = g.task.iloc[0]
        if task == "agent": g = g[g.ContextTokens + g.GeneratedTokens <= 32768]  # agent turns that fit on the device
        if len(g) < 30: continue
        M = points(g, task, "measured").set_index("option"); Pp = points(g, task, "predicted").set_index("option")
        for mode, df in (("measured", M), ("predicted", Pp)):
            o = df.reset_index(); o["trace"], o["task"], o["mode"], o["n"] = name, task, mode, len(g); allp.append(o)
        km, kp = picks(M.reset_index(), task), picks(Pp.reset_index(), task)
        Mr = M.reset_index()
        for k in km:
            true_opt = Mr.loc[km[k], "option"]; pred_opt = Pp.reset_index().loc[kp[k], "option"]
            allk.append(dict(trace=name, task=task, pick=k, option=true_opt, E_J=M.loc[true_opt, "E"], T_s=M.loc[true_opt, "T"], Q=M.loc[true_opt, "Q"],
                             predicted_option=pred_opt, regret_E_pct=100 * (M.loc[pred_opt, "E"] / M.loc[true_opt, "E"] - 1), same=pred_opt == true_opt))
        loc = M[M.index != "cloud"]; cq = M.loc["cloud", "Q"]
        okq = loc[loc.Q >= cq - 1e-9]
        for k, sub in (("random_any_variant", loc), ("random_at_cloud_quality", okq)):
            allk.append(dict(trace=name, task=task, pick=k, option=f"uniform over {len(sub)}", E_J=sub.E.mean(), T_s=sub["T"].mean(), Q=sub.Q.mean()))
        allk.append(dict(trace=name, task=task, pick="cloud_reference", option=f"cloud ({SC})", E_J=M.loc["cloud", "E"], T_s=M.loc["cloud", "T"], Q=cq))
        for front in ("front3d", "front2d"):
            t_, p_ = set(M.index[M[front]]), set(Pp.index[Pp[front]])
            alls.append(dict(holdout=HOLD, trace=name, task=task, front=front, n_options=len(M), true_size=len(t_), pred_size=len(p_),
                             precision=len(t_ & p_) / len(p_), recall=len(t_ & p_) / len(t_),
                             energy_MAPE_pct=100 * float(np.mean(abs(Pp.E[loc.index] / loc.E - 1))), latency_MAPE_pct=100 * float(np.mean(abs(Pp["T"][loc.index] / loc["T"] - 1)))))
    sfx = "" if HOLD == "model" else "_variant_holdout"
    pd.concat(allp).to_csv(f"{D}/pareto_points{sfx}.csv", index=False)
    K = pd.DataFrame(allk); K.to_csv(f"{D}/pareto_picks{sfx}.csv", index=False)
    Sx = pd.DataFrame(alls); Sx.to_csv(f"{D}/pareto_selection{sfx}.csv", index=False)
    pd.set_option("display.width", 250); print(K.round(3).to_string()); print(Sx.round(3).to_string())
