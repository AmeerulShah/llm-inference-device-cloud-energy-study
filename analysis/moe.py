"""Mixture-of-experts on the device vs in the cloud (block M; same model on both sides: Qwen3-30B-A3B-Instruct-2507).
(1) Device: decode energy per token and quality of the MoE vs the dense variants (chip counters and x DEV_K).
(2) Same model, same quality: device J/token vs ML.ENERGY's measured cloud curve for this model (H100 1 GPU, B200) x server boundary 1.8
    -> break-even concurrency.  (3) Equal-or-better quality: device MoE vs the cloud's dense Llama 3.1 8B curve.
Output: data/derived/moe.csv  Usage: python moe.py <derived_dir> <cloud_mlenergy_dir> [DEV_K]"""
import sys, json
import numpy as np, pandas as pd
D, ME = sys.argv[1], sys.argv[2]; K = float(sys.argv[3]) if len(sys.argv) > 3 else 2.23; MOE = "Qwen3-30B-A3B-Instruct-2507-4bit"
S = pd.read_csv(f"{D}/A_summary.csv"); Q = pd.read_csv(f"{D}/E_summary.csv")
try: HE = pd.read_csv(f"{D}/humaneval_scores.csv").set_index("variant").pass_at_1
except FileNotFoundError: HE = pd.Series(dtype=float)
dec = S[(S.kind == "decode") & (S.L == 512)].copy(); dec["J_tok"] = dec.E_J / dec.O
q = Q.pivot_table(index="variant", columns="ds", values="acc"); q["chat"] = q[["gsm8k", "mmlu"]].mean(axis=1); q["code"] = HE.reindex(q.index)
T = dec.set_index("variant")[["params_b", "prec", "J_tok", "gen_tps"]].join(q[["gsm8k", "mmlu", "chat", "code"]])
pd.set_option("display.width", 200)
print(T.sort_values("J_tok").round(3).to_string())
def curve(model_file, gpu, ngpu=1):
    f = json.load(open(f"{ME}/models/{model_file}"))
    c = sorted((x["avg_batch_size"], x["energy_per_token_joules"]) for x in f["configurations"] if x["gpu_model"] == gpu and x["num_gpus"] == ngpu)
    return np.array(c)
def breakeven(dev_j, cv, b=1.8):
    load, j = cv[:, 0], cv[:, 1] * b
    if dev_j >= j[0]: return f"< {load[0]:.0f}"
    if dev_j <= j[-1]: return f"> {load[-1]:.0f}"
    return round(float(np.exp(np.interp(-np.log(dev_j), -np.log(j), np.log(load)))), 1)
rows = []
if MOE in T.index:
    dj = T.loc[MOE, "J_tok"]
    for ref, fname in (("same model (Qwen3-30B-A3B-Instruct-2507)", "Qwen__Qwen3-30B-A3B-Instruct-2507__lm-arena-chat.json"), ("cloud dense Llama 3.1 8B", "meta-llama__Llama-3.1-8B-Instruct__lm-arena-chat.json")):
        for gpu in ("H100", "B200"):
            cv = curve(fname, gpu)
            if not len(cv): continue
            for bname, k in (("chip", 1.0), ("system", K)):
                rows.append(dict(cloud_model=ref, gpu=gpu, device_boundary=bname, device_J_tok=dj * k, breakeven_concurrency=breakeven(dj * k, cv),
                                 cloud_J_tok_at_8=1.8 * cv[0, 1], cloud_J_tok_at_64=1.8 * float(np.exp(np.interp(np.log(64), np.log(cv[:, 0]), np.log(cv[:, 1]))))))
    R = pd.DataFrame(rows); R.to_csv(f"{D}/moe.csv", index=False); print(R.round(3).to_string())
else:
    print("MoE variant not in A_summary yet")
