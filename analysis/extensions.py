"""Generalisation checks for the device-vs-cloud break-even (added in the 2026-11-28 gap audit).
Same model on both sides (Llama 3.1 8B decode, energy per output token). The cloud curve is ML.ENERGY measured GPU energy x server boundary.
(1) Break-even concurrency for: chip vs whole-system device boundary, H100 vs B200, and a device that is 0.25x-2x as efficient as this Mac
    (a stand-in for phones/NPUs and future chips: the result as a function of device efficiency, since only one device was measured).
(2) Device-side concurrency: energy per output token on the Mac when it serves b requests at once (block G1), e.g. parallel agent calls.
Output: data/derived/breakeven_general.csv, device_concurrency.csv"""
import sys, json, os
import numpy as np, pandas as pd
D = sys.argv[1] if len(sys.argv) > 1 else "data/derived"; ME = sys.argv[2] if len(sys.argv) > 2 else "data/cloud_mlenergy"
f = json.load(open(f"{ME}/models/meta-llama__Llama-3.1-8B-Instruct__lm-arena-chat.json"))
curves = {}
for c in f["configurations"]:
    if c["num_gpus"] == 1: curves.setdefault(c["gpu_model"], []).append((c["avg_batch_size"], c["energy_per_token_joules"]))
curves = {g: np.array(sorted(v)) for g, v in curves.items()}
S = pd.read_csv(f"{D}/A_summary.csv")
dev = S[(S.kind == "decode") & S.variant.str.contains("Llama-3.1-8B") & (S.L == 512)].set_index("prec").eval("E_J / O")

def breakeven(dev_j, curve, boundary):
    load, j = curve[:, 0], curve[:, 1] * boundary
    if dev_j >= j[0]: return float(load[0]) if dev_j == j[0] else f"< {load[0]:.0f}"
    if dev_j <= j[-1]: return f"> {load[-1]:.0f}"
    return float(np.exp(np.interp(-np.log(dev_j), -np.log(j), np.log(load))))

rows = []
for prec, dj in dev.items():
    for k_name, k in (("chip", 1.0), ("system", 2.23)):
        for m in (0.25, 0.5, 1.0, 2.0):
            for gpu, cv in curves.items():
                rows.append(dict(device_prec=prec, device_boundary=k_name, device_efficiency_x=m, device_J_per_token=dj * k / m, gpu=gpu,
                                 breakeven_concurrency_boundary1_8=breakeven(dj * k / m, cv, 1.8), breakeven_concurrency_boundary1_0=breakeven(dj * k / m, cv, 1.0)))
B = pd.DataFrame(rows); B.to_csv(f"{D}/breakeven_general.csv", index=False)
pd.set_option("display.width", 200); print(B.round(3).to_string())

G = pd.read_csv(f"{D}/G_runs.csv"); g1 = G[(G.part == "G1") & G.batch.notna() & G.gen_tokens.notna()].copy()
g1["J_per_token"] = g1.E_J / g1.gen_tokens; g1["model"] = g1.repo.str.split("/").str[-1]
C = g1.groupby(["model", "batch"]).J_per_token.median().unstack(); C.to_csv(f"{D}/device_concurrency.csv"); print(C.round(3).to_string())

# (3) Efficiency gain the device would need to match the cloud at a given concurrency (same model, Llama 3.1 8B 4-bit decode)
req = []
for gpu, cv in curves.items():
    for load in (8, 16, 32, 64, 256):
        cj = float(np.exp(np.interp(np.log(load), np.log(cv[:, 0]), np.log(cv[:, 1]))))
        for k_name, k in (("chip", 1.0), ("system", 2.23)):
            req.append(dict(gpu=gpu, concurrency=load, cloud_J_per_token_x1_8=1.8 * cj, device_boundary=k_name, device_gain_needed_x=dev["4bit"] * k / (1.8 * cj)))
R = pd.DataFrame(req); R.to_csv(f"{D}/device_gain_needed.csv", index=False); print(R.pivot_table(index=["gpu", "concurrency"], columns="device_boundary", values="device_gain_needed_x").round(2).to_string())
