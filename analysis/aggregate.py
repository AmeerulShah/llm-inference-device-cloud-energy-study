"""Turn raw campaign records into tidy tables (data/derived/*.csv).
Energy = CPU + GPU + DRAM + Neural Engine counters (mJ -> J). 'dyn' = total minus the variant's idle power x duration."""
import json, glob, os, sys, math
import numpy as np, pandas as pd
RAW = sys.argv[1] if len(sys.argv) > 1 else "data/raw"; OUT = sys.argv[2] if len(sys.argv) > 2 else "data/derived"
os.makedirs(OUT, exist_ok=True)
COMP = ["cpu", "gpu", "dram", "ane"]
def bits(prec): return {"4bit": 4, "8bit": 8, "bf16": 16}[prec]
rows = {"A": [], "C": [], "D": [], "E": [], "idle": []}
IFP = os.path.join(os.path.dirname(os.path.abspath(RAW)), "interference.txt")  # windows when other work ran on the Mac
IF = [tuple(map(float, l.split()[:2])) for l in open(IFP) if l.strip() and not l.startswith("#")] if os.path.exists(IFP) else []
def disturbed(r):
    t1 = r.get("t"); t0 = t1 - r.get("wall_s", 0) if t1 else None
    return t1 is not None and any(t0 < b and t1 > a for a, b in IF)
n_dropped = 0
def sys_delta(a, b):
    """Whole-system energy from the battery controller between two log snapshots.
    AccumulatedSystemLoad sums 1 Hz mW samples (so the delta is mJ); it is published about every 60 s, so use it only for windows of minutes."""
    if not a or not b or "AccumulatedSystemLoad" not in a or "AccumulatedSystemLoad" not in b: return {}
    n = b["SystemLoadAccumulatorCount"] - a["SystemLoadAccumulatorCount"]
    if n <= 0: return {}
    return dict(sys_J=(b["AccumulatedSystemLoad"] - a["AccumulatedSystemLoad"]) / 1000, sys_samples=n, sys_W=(b["AccumulatedSystemLoad"] - a["AccumulatedSystemLoad"]) / n / 1000)
for fn in sorted(glob.glob(f"{RAW}/*.jsonl")):
    if fn.endswith((".gsm8k.jsonl", ".mmlu.jsonl", ".humaneval.jsonl")) or os.path.basename(fn).startswith("blockG"): continue  # per-question outputs; block G parsed below
    recs = [json.loads(l) for l in open(fn)]
    idle = next((r for r in recs if r.get("block") == "idle"), None)
    if not idle: continue
    v = idle["variant"]
    iw = next((r for r in recs if r.get("block") == "idle_warm"), idle)  # v3: idle measured right after the thermal warm-up
    idle_w = {k: iw["energy_mj"][k] / 1000 / iw["wall_s"] for k in COMP}
    base = dict(variant=v["id"], family=v["family"], params_b=v["params_b"], prec=v["prec"], bits=bits(v["prec"]))
    rows["idle"].append(dict(base, **{f"idle_w_{k}": idle_w[k] for k in COMP}, power=idle.get("power")))
    prev_sys = None
    for r in recs:
        b = r.get("block"); sysd = sys_delta(prev_sys, r.get("sys")); prev_sys = r.get("sys") or prev_sys
        if b not in ("A", "C", "D", "E") or "error" in r or r.get("calibration"): continue
        if disturbed(r): n_dropped += 1; continue
        e = {k: r["energy_mj"][k] / 1000 for k in COMP}; tot = sum(e.values())
        d = dict(base, wall_s=r["wall_s"], E_J=tot, **{f"E_{k}_J": e[k] for k in COMP},
                 E_dyn_J=tot - sum(idle_w.values()) * r["wall_s"])
        d.update(temp_max=(r.get("temp") or {}).get("t_max"))
        if b == "A": d.update(kind=r["kind"], L=r["L"], O=r["O"], rep=r["rep"], n_inner=r.get("n_inner", 1), prompt_tps=r["prompt_tps"], gen_tps=r["gen_tps"], peak_mem_gb=r["peak_mem_gb"])
        if b == "C": d.update(mode=r["mode"], P=r["P"], A=r["A"], rep=r["rep"])
        if b == "D": d.update(rep=r["rep"])
        if b == "E": d.update(ds=r["ds"], n=r["n"], acc=r["acc"], e_version=r.get("e_version", 1), gen_tokens=r.get("gen_tokens"), max_tokens=r.get("max_tokens"), t=r["t"], **sysd)
        rows[b].append(d)
for k, v in rows.items(): pd.DataFrame(v).to_csv(f"{OUT}/{k}_runs.csv", index=False)
A = pd.DataFrame(rows["A"])
if len(A):
    g = A.groupby(["variant", "family", "params_b", "prec", "bits", "kind", "L", "O"])
    S = g.agg(n=("E_J", "size"), E_J=("E_J", "mean"), E_sd=("E_J", "std"), E_dyn_J=("E_dyn_J", "mean"), wall_s=("wall_s", "mean"),
              E_gpu_J=("E_gpu_J", "mean"), E_cpu_J=("E_cpu_J", "mean"), E_dram_J=("E_dram_J", "mean"), prompt_tps=("prompt_tps", "mean"), gen_tps=("gen_tps", "mean"), peak_mem_gb=("peak_mem_gb", "max")).reset_index()
    S["cv_pct"] = 100 * S.E_sd / S.E_J; S["ci95_J"] = 1.96 * S.E_sd / np.sqrt(S.n)
    S.to_csv(f"{OUT}/A_summary.csv", index=False)
C = pd.DataFrame(rows["C"])
if len(C):
    Cs = C.groupby(["variant", "params_b", "P", "A", "mode"]).agg(E_J=("E_J", "mean"), wall_s=("wall_s", "mean"), n=("E_J", "size")).reset_index()
    piv = Cs.pivot_table(index=["variant", "params_b", "P", "A"], columns="mode", values="E_J").reset_index()
    piv["energy_ratio_uncached_over_cached"] = piv["uncached"] / piv["cached"]; piv.to_csv(f"{OUT}/C_summary.csv", index=False)
E = pd.DataFrame(rows["E"])
if len(E):
    E = E.sort_values("t").groupby(["variant", "ds"], as_index=False).tail(1)  # keep the latest quality run (v2 supersedes v1)
    E["J_per_item"] = E.E_J / E.n; E["J_per_correct"] = np.where(E.acc > 0, E.E_J / (E.acc * E.n), np.nan)
    E.to_csv(f"{OUT}/E_summary.csv", index=False)
print({k: len(v) for k, v in rows.items()}, "dropped (interference):", n_dropped)

# ---- block G (gap-analysis additions) ----
gf = f"{RAW}/blockG.jsonl"
if os.path.exists(gf):
    G = []; prev = None
    for l in open(gf):
        r = json.loads(l); sd = sys_delta(prev, r.get("sys")); prev = r.get("sys") or prev
        if "error" in r or "energy_mj" not in r: continue
        e = {k: r["energy_mj"][k] / 1000 for k in COMP}
        d = {k: v for k, v in r.items() if k not in ("energy_mj", "sys", "therm")}
        d.update(E_J=sum(e.values()), **{f"E_{k}_J": e[k] for k in COMP}, **sd, therm_cpu_limit=(r.get("therm") or {}).get("CPU_Speed_Limit"))
        G.append(d)
    pd.DataFrame(G).to_csv(f"{OUT}/G_runs.csv", index=False); print("G rows", len(G))
