"""Physics-based (roofline-style) energy and time model for on-device LLM inference, fitted ONCE across all variants.
Decode energy per token  e(d) = a1*W + a2*KV(d) + a3*Fattn(d) + a0      (W weight bytes read per token, KV cache bytes read, attention FLOPs)
Prefill energy           E(L) = b1*Flin*L + b2*Fattn_sum(L) + b3*W*ceil(L/2048) + b0   (linear-layer FLOPs, attention FLOPs, weight re-reads per 2048-token chunk)
Architecture facts come from each model's config.json (data/model_configs). Evaluated leave-one-variant-out (predicting unseen models)."""
import json, os, sys, math, glob
import numpy as np, pandas as pd
from scipy.optimize import nnls
D = sys.argv[1] if len(sys.argv) > 1 else "data/derived"; CFG = sys.argv[2] if len(sys.argv) > 2 else "data/model_configs"
BITS_EFF = {4: 4.5, 8: 8.5, 16: 16.0}  # group-wise quantization (group 64) adds an fp16 scale and bias per group

def arch(variant):
    base = variant.rsplit("-", 1)[0]
    f = next((p for p in glob.glob(f"{CFG}/{base}-*.json")), None)
    c = json.load(open(f)); t = c.get("text_config", c)
    g = lambda k, d=None: t.get(k, c.get(k, d))
    nl, h, inter = g("num_hidden_layers"), g("hidden_size"), g("intermediate_size")
    nh = g("num_attention_heads") or 8; nkv = g("num_key_value_heads") or 4; hd = g("head_dim") or h // nh
    vocab = g("vocab_size") or 262208; tied = g("tie_word_embeddings", True) is not False
    win = g("sliding_window"); pat = g("sliding_window_pattern")
    if "gemma" in base.lower():
        pat = pat or 6; win = win or 1024
        n_global = nl // pat; n_local = nl - n_global
    else:
        n_global, n_local, win = nl, 0, None
    p_layer = h * nh * hd * 2 + 2 * h * nkv * hd + 3 * h * inter
    P_lin = nl * p_layer + vocab * h            # parameters touched per token (incl. output head)
    P_store = nl * p_layer + vocab * h * (1 if tied else 2)
    return dict(nl=nl, nh=nh, nkv=nkv, hd=hd, P_lin=P_lin, P_store=P_store, n_global=n_global, n_local=n_local, win=win)

def eff_ctx(a, d):  # summed over layers: attended context length
    loc = min(d, a["win"]) if a["win"] else 0
    return a["n_global"] * d + a["n_local"] * loc

def feats_decode(a, bits, d):
    W = BITS_EFF[bits] / 8 * a["P_store"] / 1e9                     # GB read per token
    KV = 2 * a["nkv"] * a["hd"] * 2 * eff_ctx(a, d) / 1e9               # GB of KV cache read per token (fp16)
    Fa = 4 * a["nh"] * a["hd"] * eff_ctx(a, d) / 1e9                    # GFLOP attention per token
    return [W, KV, Fa, 1.0]

def feats_prefill(a, bits, L):
    Flin = 2 * a["P_lin"] * L / 1e12                                    # TFLOP
    # attention FLOPs summed over positions: 4*nh*hd*sum_i ctx(i)
    if a["win"]:
        loc = sum(min(i, a["win"]) for i in range(0, L, max(1, L // 512))) * max(1, L // 512)
    else:
        loc = 0
    Fat = 4 * a["nh"] * a["hd"] * (a["n_global"] * L * L / 2 + a["n_local"] * loc) / 1e12
    W = BITS_EFF[bits] / 8 * a["P_store"] / 1e9 * math.ceil(L / 2048)
    return [Flin, Fat, W, 1.0]

def has_cfg(variant):
    return bool(glob.glob(f"{CFG}/{variant.rsplit('-', 1)[0]}-*.json"))

def build(S):
    dec, pre, combo = [], [], []
    for r in S.itertuples():
        if not has_cfg(r.variant): continue  # e.g. the MoE model (block M) is analysed separately (analysis/moe.py)
        a = arch(r.variant)
        if r.kind == "decode": dec.append((r.variant, feats_decode(a, r.bits, int(r.L + r.O / 2)), r.E_J / r.O, r.wall_s / r.O))
        elif r.kind == "prefill": pre.append((r.variant, feats_prefill(a, r.bits, int(r.L)), r.E_J, r.wall_s))
        else: combo.append(r)
    return dec, pre, combo

def fit(rows, ycol):
    X = np.array([f for _, f, *_ in rows]); y = np.array([t[ycol] for t in rows])
    w = 1 / y  # relative-error weighting
    coef, _ = nnls(X * w[:, None], y * w); return coef

def predict_combo(cd, cp, r):
    a = arch(r.variant)
    e = float(np.dot(cp, feats_prefill(a, r.bits, int(r.L))))
    e += sum(float(np.dot(cd, feats_decode(a, r.bits, int(r.L + k)))) for k in range(0, int(r.O), max(1, int(r.O) // 16))) * max(1, int(r.O) // 16)
    return e

if __name__ == "__main__":
    S = pd.read_csv(f"{D}/A_summary.csv")
    dec, pre, combo = build(S); variants = sorted(v for v in S.variant.unique() if has_cfg(v)); out = {}
    for name, rows in [("decode_J_per_token", dec), ("prefill_J", pre)]:
        errs = []
        for v in variants:
            tr = [r for r in rows if r[0] != v]; te = [r for r in rows if r[0] == v]
            if not te or len(set(r[0] for r in tr)) < 2: continue
            c = fit(tr, 2); errs += [abs(np.dot(c, f) - y) / y for _, f, y, _ in te]
        out[f"{name}_LOVO_MAPE_pct"] = 100 * float(np.mean(errs)) if errs else None
        c_all = fit(rows, 2); out[f"{name}_coef"] = [float(x) for x in c_all]
        out[f"{name}_inSample_MAPE_pct"] = 100 * float(np.mean([abs(np.dot(c_all, f) - y) / y for _, f, y, _ in rows]))
    cd, cp = fit(dec, 2), fit(pre, 2)
    ce = [abs(predict_combo(cd, cp, r) - r.E_J) / r.E_J for r in combo]
    out["combo_from_global_fit_MAPE_pct"] = 100 * float(np.mean(ce)) if ce else None
    out["n_variants"] = len(variants)
    json.dump(out, open(f"{D}/energy_physics_metrics.json", "w"), indent=1); print(json.dumps(out, indent=1))
