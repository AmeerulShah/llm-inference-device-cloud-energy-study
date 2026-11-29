"""Trace-driven evaluation of request-placement policies (on-device variant vs cloud).
Local energy/latency come from per-variant fits of the measured prefill and decode runs; quality from measured benchmarks.
Cloud energy uses published per-token figures (research/cloud-energy-sources.md) with stated boundaries; all cloud inputs are swept in sensitivity runs."""
import sys, os, json, itertools
import numpy as np, pandas as pd
D = sys.argv[1]; TRACES = sys.argv[2:]  # csv files with columns ContextTokens, GeneratedTokens[, CachedTokens], plus a 'task' column (chat|code|agent)
S = pd.read_csv(f"{D}/A_summary.csv"); Q = pd.read_csv(f"{D}/E_summary.csv")
try: HE = pd.read_csv(f"{D}/humaneval_scores.csv").set_index("variant").pass_at_1
except FileNotFoundError: HE = pd.Series(dtype=float)

# --- local models: E(L,O) and T(L,O) per variant ---
LOC = {}
for v, g in S.groupby("variant"):
    pf = g[g.kind == "prefill"].sort_values("L"); dc = g[g.kind == "decode"].sort_values("L")
    if len(pf) < 3 or len(dc) < 2: continue
    q = Q[Q.variant == v].set_index("ds").acc
    LOC[v] = dict(pE=np.polyfit(pf.L, pf.E_J, 2), pT=np.polyfit(pf.L, pf.wall_s, 2), dE=np.polyfit(dc.L, dc.E_J / dc.O, 1), dT=np.polyfit(dc.L, dc.wall_s / dc.O, 1),
                  maxL=int(pf.L.max()), params_b=float(g.params_b.iloc[0]), bits=int(g.bits.iloc[0]),
                  q_chat=float(np.nanmean([q.get("gsm8k", np.nan), q.get("mmlu", np.nan)])), q_code=float(HE.get(v, np.nan)))
# Device energy boundary (block H measured DEV_K = 2.23 for decode and prefill): chip counters (CPU+GPU+DRAM+ANE) x DEV_K = marginal whole-system energy (fans, storage, rest of SoC, power delivery).
# DEV_K = 1 reproduces the chip-only boundary; block H measures DEV_K (bench/block_h.py); the cloud side is at server level (boundary factor).
DEV_K = float(os.environ.get("DEV_K", 1.0))
QTOL = float(os.environ.get("QTOL", 0.0))  # equal-quality tolerance (accuracy points as a fraction); 0 = at least as accurate as the cloud model
def local(v, L, O, cached=0):
    m = LOC[v]
    # with a cached prefix, only the new tokens are prefilled (cost = E_prefill(L) - E_prefill(cached), which keeps attention to the cached context)
    e = np.polyval(m["pE"], L) - (np.polyval(m["pE"], cached) if cached else 0)
    t = np.polyval(m["pT"], L) - (np.polyval(m["pT"], cached) if cached else 0)
    e += O * np.polyval(m["dE"], L + O / 2); t += O * np.polyval(m["dT"], L + O / 2)
    return DEV_K * max(e, 0), max(t, 0)

# --- cloud model ---
# Cloud energy per output token e_m(n): ML.ENERGY measured GPU energy at concurrency n for the same model on one GPU (vLLM, LM Arena chat), log-interpolated
# and clamped to the measured range; boundary beta = 1.8 (GPU = 55.9% of server energy, Luo et al. 2026). Prompt tokens are charged separately at a fixed,
# load-independent prefill cost (prefill is compute-bound): E_IN_PER_B J per prompt token per billion active parameters (8B -> 0.024 J; estimate:
# ~2 FLOP/parameter/token at ~400 TFLOP/s and ~600 W on an H100), cached prompt tokens at CACHE_FRAC of that. The cloud may serve any model with a measured
# curve whose quality meets the floor (the reference model's quality); it picks the lowest-energy one, exactly like the device side.
# fleet_calibrated: Google 2025 (Elsworth et al.): production accelerator energy is 1.4x a highly utilized benchmark, full stack 1.72x accelerator;
# applied to each model's curve at 256 concurrent requests (the highly utilized regime; clamped to the highest measured load).
ME = os.path.join(os.path.dirname(os.path.abspath(D)), "cloud_mlenergy")
CLOUD_MODELS = {"Llama-3.1-8B (bf16)": ("meta-llama__Llama-3.1-8B-Instruct__lm-arena-chat.json", "Meta-Llama-3.1-8B-Instruct-8bit", 8.0),
                "Qwen3-30B-A3B (bf16)": ("Qwen__Qwen3-30B-A3B-Instruct-2507__lm-arena-chat.json", "Qwen3-30B-A3B-Instruct-2507-4bit", 3.3)}
CURVE = {}
for name, (fn, proxy, act) in CLOUD_MODELS.items():
    try:
        f = json.load(open(os.path.join(ME, "models", fn)))
        c = sorted((x["avg_batch_size"], x["energy_per_token_joules"], x["median_itl_ms"] / 1000) for x in f["configurations"] if x["gpu_model"] == "H100" and x["num_gpus"] == 1)
        CURVE[name] = np.array(c)
    except FileNotFoundError: pass
E_IN_PER_B = float(os.environ.get("E_IN_PER_B", 0.003)); CACHE_FRAC = float(os.environ.get("CACHE_FRAC", 0.1))
CLOUD = {"h100_load8": dict(load=8, boundary=1.8, util=1.0), "h100_load64": dict(load=64, boundary=1.8, util=1.0),
         "h100_load256": dict(load=256, boundary=1.8, util=1.0), "fleet_calibrated": dict(load=256, boundary=1.72, util=1.4)}
REF = "Meta-Llama-3.1-8B-Instruct-8bit"   # quality floor = the 8B cloud reference model (measured on the device in 8-bit as a stand-in for bf16)
NET_J_PER_TOKEN = 4 / 1e9 * 0.06 * 3.6e6  # ~4 bytes per token, 0.06 kWh/GB
RTT_S = 0.3
def at_load(cv, n, col): return float(np.exp(np.interp(np.log(n), np.log(cv[:, 0]), np.log(cv[:, col]))))
def cloud_option(name, sc, L, O, cached=0, load=None):
    c = CLOUD[sc] if isinstance(sc, str) else sc; cv = CURVE[name]; n = c["load"] if load is None else load; act = CLOUD_MODELS[name][2]
    e_out = at_load(cv, n, 1); e_in = E_IN_PER_B * act
    e = c["boundary"] * c["util"] * (e_out * O + e_in * (L - cached) + CACHE_FRAC * e_in * cached) + NET_J_PER_TOKEN * (L + O)
    return e, RTT_S + O * at_load(cv, n, 2)
def cloud_q(sc, task):
    return qual(REF, task) if REF in LOC else np.nan
def cloud_quality(name, task):
    p = CLOUD_MODELS[name][1]; return qual(p, task) if p in LOC else np.nan
def cloud(sc, L, O, cached=0, task="chat", qfloor=None):
    """Lowest-energy cloud model whose quality meets the floor (default: the reference model's quality). Returns (energy J, latency s)."""
    fl = cloud_q(sc, task) if qfloor is None else qfloor
    opts = [cloud_option(m, sc, L, O, cached) for m in CURVE if cloud_quality(m, task) >= fl - 1e-9]
    return min(opts) if opts else cloud_option("Llama-3.1-8B (bf16)", sc, L, O, cached)

SLO = dict(chat=dict(t=float(os.environ.get("SLO_CHAT", 20.0))), code=dict(t=float(os.environ.get("SLO_CODE", 2.0))), agent=dict(t=float(os.environ.get("SLO_AGENT", 30.0))))  # code completion is interactive (2 s); 15 s in sensitivity
def qual(v, task):
    m = LOC[v]; return m["q_code"] if task in ("code", "agent") else m["q_chat"]

def decide(policy, task, L, O, cached, sc, qmin):
    feas = [v for v in LOC if L <= LOC[v]["maxL"] and not np.isnan(qual(v, task))]
    opts = []
    for v in feas:
        e, t = local(v, L, O, cached); opts.append((v, e, t, qual(v, task)))
    cq = cloud_q(sc, task); ce, ct = cloud(sc, L, O, cached, task, cq - QTOL)
    if policy == "always_cloud": return ("cloud", ce, ct, cq)
    if policy.startswith("fixed:"):
        v = policy.split(":", 1)[1]
        if v in LOC and L <= LOC[v]["maxL"]: e, t = local(v, L, O, cached); return (v, e, t, qual(v, task))
        return ("cloud", ce, ct, cq)
    if policy == "smallest":
        o = min(opts, key=lambda x: LOC[x[0]]["params_b"] * LOC[x[0]]["bits"], default=None); return o or ("cloud", ce, ct, cq)
    if policy == "best_local":
        o = max(opts, key=lambda x: x[3], default=None); return o or ("cloud", ce, ct, cq)
    if policy == "threshold":  # local default model if the prompt is short, else cloud
        if L <= 2048 and opts: return max(opts, key=lambda x: x[3])
        return ("cloud", ce, ct, cq)
    if policy == "energy_aware_matched":  # equal-quality comparison: local only if at least as good as the cloud model for this task
        ok = [o for o in opts if o[2] <= SLO[task]["t"] and o[3] >= cq - QTOL - 1e-9] + [("cloud", ce, ct, cq)]
        return min(ok, key=lambda x: x[1])
    if policy == "energy_aware":  # cheapest option meeting the latency target and the quality floor
        ok = [o for o in opts if o[2] <= SLO[task]["t"] and o[3] >= qmin[task]] + ([("cloud", ce, ct, cq)] if ct <= SLO[task]["t"] * 2 else [])
        return min(ok, key=lambda x: x[1]) if ok else ("cloud", ce, ct, cq)
    raise ValueError(policy)

def run(trace, sc, qmin, policies):
    out = []
    for p in policies:
        E = T = Qs = miss = local_n = 0
        for r in trace.itertuples():
            cached = int(getattr(r, "CachedTokens", 0) or 0)
            v, e, t, q = decide(p, r.task, int(r.ContextTokens), int(r.GeneratedTokens), cached, sc, qmin)
            E += e; T += t; Qs += q; miss += t > SLO[r.task]["t"]; local_n += v != "cloud"
        n = len(trace); out.append(dict(policy=p, cloud=sc, n=n, kWh_per_1k=E / n * 1000 / 3.6e6, mean_latency_s=T / n, slo_miss_pct=100 * miss / n, mean_quality=Qs / n, local_pct=100 * local_n / n))
    return out

def load_trace(path, n=int(os.environ.get("NTRACE", 20000)), seed=7):
    """Accepts the reduced trace format (trace, task, session, idx, t_s, prompt, cached, output) or the older Azure-2023 format."""
    t = pd.read_csv(path)
    if "prompt" in t.columns:
        t = t.rename(columns={"prompt": "ContextTokens", "output": "GeneratedTokens", "cached": "CachedTokens"})
        t["task"] = t["task"].replace({"api": "chat"})
        base = os.path.basename(path).split(".")[0]
        if t.trace.nunique() == 1 and base != t.trace.iloc[0] and base.startswith(t.trace.iloc[0]): t["trace"] = base  # azure2024_chat / azure2024_code
    else:
        t["trace"] = os.path.basename(path).split(".")[0]
    t = t[(t.ContextTokens > 0) & (t.GeneratedTokens > 0)]
    return t.sample(n=min(n, len(t)), random_state=seed)

def feasibility(tr):
    """Share of requests whose context fits each local variant (memory and context window), per trace."""
    rows = []
    for name, g in tr.groupby("trace"):
        maxL = max(m["maxL"] for m in LOC.values()) if LOC else 0
        rows.append(dict(trace=name, n=len(g), task=g.task.iloc[0], median_prompt=int(g.ContextTokens.median()), median_output=int(g.GeneratedTokens.median()),
                         fits_32k_pct=100 * (g.ContextTokens + g.GeneratedTokens <= 32768).mean(), fits_8k_pct=100 * (g.ContextTokens + g.GeneratedTokens <= 8192).mean(),
                         cached_share_pct=100 * g.CachedTokens.sum() / g.ContextTokens.sum() if "CachedTokens" in g else 0))
    return pd.DataFrame(rows)

if __name__ == "__main__":
    import os
    tr = pd.concat([load_trace(t) for t in TRACES], ignore_index=True)
    if "CachedTokens" not in tr: tr["CachedTokens"] = 0
    tr["CachedTokens"] = tr["CachedTokens"].fillna(0)
    F = feasibility(tr); F.to_csv(f"{D}/trace_feasibility.csv", index=False); print(F.round(1).to_string())
    default = max((v for v in LOC if LOC[v]["bits"] == 4), key=lambda v: LOC[v]["params_b"], default=None)
    policies = ["always_cloud", f"fixed:{default}", "smallest", "best_local", "threshold", "energy_aware", "energy_aware_matched"]
    rows = []
    for sc in CLOUD:
        for qc, qk in [(0.45, 0.40), (0.55, 0.50)]:
            for name, g in tr.groupby("trace"):
                for r in run(g, sc, dict(chat=qc, code=qk, agent=qk), policies): r.update(trace=name, qmin_chat=qc, qmin_code=qk); rows.append(r)
    R = pd.DataFrame(rows); R.to_csv(f"{D}/policy_results.csv", index=False); print(R.round(3).to_string())
    # requests for live validation on the Mac (block F): 50 per trace, decisions of every policy (default cloud scenario and quality floor)
    if os.environ.get("EXPORT_F"):
        smp = tr.groupby("trace", group_keys=False).apply(lambda g: g.sample(n=min(50, len(g)), random_state=11)).reset_index(drop=True)
        out = []
        for i, r in enumerate(smp.itertuples()):
            for p in policies:
                v, e, t, q = decide(p, r.task, int(r.ContextTokens), int(r.GeneratedTokens), int(r.CachedTokens), "h100_load64", dict(chat=0.45, code=0.40, agent=0.40))
                out.append(dict(req_id=i, trace=r.trace, task=r.task, L=int(r.ContextTokens), O=int(r.GeneratedTokens), cached=int(r.CachedTokens), policy=p, choice=v, pred_E_J=e, pred_T_s=t, quality=q))
        pd.DataFrame(out).to_csv(f"{D}/f_requests.csv", index=False); print("block F requests:", len(out))
