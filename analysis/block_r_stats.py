"""Statistics for block R (30-repetition headline replication). Usage: python analysis/block_r_stats.py data/raw/blockR.jsonl data/derived/blockR_stats.csv"""
import json, sys, random, statistics as st
src, out = sys.argv[1], sys.argv[2]
R = [json.loads(l) for l in open(src)]
GPU8 = {"Meta-Llama-3.1-8B-Instruct-4bit": ("H100 Llama-3.1-8B bf16 at 8", 0.455)}
rows = []
for repo in dict.fromkeys(r["repo"] for r in R if r.get("kind") == "decode"):
    d = [r for r in R if r.get("repo") == repo and r.get("kind") == "decode" and r.get("gen_tokens")]
    jt = [sum(r["energy_mj"][k] for k in ("cpu", "gpu", "dram", "ane")) / 1000 / r["gen_tokens"] for r in d]
    tps = [r["gen_tps"] for r in d]
    rng = random.Random(1); boots = sorted(st.mean(rng.choices(jt, k=len(jt))) for _ in range(10000))
    m, sd = st.mean(jt), st.stdev(jt)
    rows.append(dict(variant=repo.split("/")[-1], n=len(jt), j_per_token_mean=round(m, 4), sd=round(sd, 4), cv_pct=round(100 * sd / m, 2),
                     ci95_lo=round(boots[249], 4), ci95_hi=round(boots[9749], 4), median=round(st.median(jt), 4),
                     tps_mean=round(st.mean(tps), 1), power=",".join(sorted({str(r.get("power")) for r in d}))))
import csv
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows: print(r)
