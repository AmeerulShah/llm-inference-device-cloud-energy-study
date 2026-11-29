"""Is "equal quality" statistically sound? Per-variant accuracy with 95% Wilson intervals, and a paired bootstrap of each variant's
quality minus the cloud reference model's quality (Llama 3.1 8B; 8-bit as the stand-in for the cloud's bf16), on the same items.
Chat quality = mean of GSM8K and MMLU accuracy; code/agent quality = HumanEval pass@1 (as in policy.py).
Output: data/derived/quality_stats.csv  Usage: python quality_stats.py <derived_dir> <raw_dir>"""
import sys, json, os, glob
import numpy as np, pandas as pd
D, RAW = sys.argv[1], sys.argv[2]; REF = "Meta-Llama-3.1-8B-Instruct-8bit"; B = 5000; rng = np.random.default_rng(0)
def items(v, ds):
    if ds == "humaneval":
        h = pd.read_csv(f"{D}/humaneval_items.csv"); h = h[h.variant == v]
        return h.set_index("task_id").passed.astype(float) if len(h) else None
    f = f"{RAW}/{v}.{ds}.jsonl"
    if not os.path.exists(f): return None
    return pd.Series([float(bool(json.loads(l)["correct"])) for l in open(f)])
def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)); return (c - h) / d, (c + h) / d
variants = sorted({os.path.basename(f)[:-len(".gsm8k.jsonl")] for f in glob.glob(f"{RAW}/*.gsm8k.jsonl")})
ref = {ds: items(REF, ds) for ds in ("gsm8k", "mmlu", "humaneval")}
rows = []
for v in variants:
    it = {ds: items(v, ds) for ds in ("gsm8k", "mmlu", "humaneval")}
    r = dict(variant=v)
    for ds, x in it.items():
        if x is None: continue
        lo, hi = wilson(x.sum(), len(x)); r.update({f"{ds}_acc": x.mean(), f"{ds}_lo": lo, f"{ds}_hi": hi})
    for task, dss in (("chat", ("gsm8k", "mmlu")), ("code", ("humaneval",))):
        if any(it[d] is None or ref[d] is None for d in dss): continue
        diffs = []
        for _ in range(B):
            s = []
            for d in dss:
                a, b = it[d].align(ref[d], join="inner"); idx = rng.integers(0, len(a), len(a))
                s.append(a.values[idx].mean() - b.values[idx].mean())
            diffs.append(np.mean(s))
        diffs = np.array(diffs); point = np.mean([it[d].align(ref[d], join="inner")[0].mean() - it[d].align(ref[d], join="inner")[1].mean() for d in dss])
        r.update({f"{task}_diff_vs_ref": point, f"{task}_diff_lo": np.quantile(diffs, 0.025), f"{task}_diff_hi": np.quantile(diffs, 0.975),
                  f"{task}_noninferior_5pt": bool(np.quantile(diffs, 0.025) > -0.05), f"{task}_p_worse": float((diffs < 0).mean())})
    rows.append(r)
R = pd.DataFrame(rows); R.to_csv(f"{D}/quality_stats.csv", index=False)
cols = ["variant", "chat_diff_vs_ref", "chat_diff_lo", "chat_diff_hi", "chat_p_worse", "code_diff_vs_ref", "code_diff_lo", "code_diff_hi", "code_p_worse"]
pd.set_option("display.width", 220); print(R[[c for c in cols if c in R]].round(3).to_string())
