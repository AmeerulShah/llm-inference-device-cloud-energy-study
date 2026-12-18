#!/usr/bin/env python3
"""Break-even cloud concurrency c* per device class, from measured curves only.

c* = the cloud max_num_seqs at which measured cloud J/token (ML.ENERGY, GPU boundary) falls to the
device's measured J/token. Cloud J/token falls with batch, so the device wins for c < c*.

Inputs:
  --dc      dc_energy.csv from load_mlenergy.py (model_id, gpu_model, max_num_seqs, energy_per_token_joules, total_params_billions)
  --device  CSV with: device_class, model_size_b, j_per_token, boundary, source
Usage:  python3 breakeven.py --dc dc_energy.csv --device devices.csv --out breakeven.csv
        python3 breakeven.py --selftest
"""
import argparse, csv, math, sys

def curves(dc_rows):
    """{(model_id, gpu): (size_b, [(batch, jpt), ...] sorted by batch)}."""
    out = {}
    for r in dc_rows:
        k = (r["model_id"], r["gpu_model"])
        size, pts = out.get(k, (float(r["total_params_billions"]), []))
        pts.append((int(r["max_num_seqs"]), float(r["energy_per_token_joules"])))
        out[k] = (size, pts)
    return {k: (s, sorted(p)) for k, (s, p) in out.items()}

def cstar(points, target):
    """Log-linear interpolation of batch where J/token crosses target. Returns (value, relation)."""
    b0, j0 = points[0]; bn, jn = points[-1]
    if target >= j0: return b0, "<="     # device already loses at the smallest measured batch
    if target <= jn: return bn, ">="     # device still wins at the largest measured batch
    for (b1, j1), (b2, j2) in zip(points, points[1:]):
        if (j1 - target) * (j2 - target) <= 0 and j1 != j2:
            # interpolate in log(batch) vs log(J/token)
            t = (math.log(target) - math.log(j1)) / (math.log(j2) - math.log(j1))
            return math.exp(math.log(b1) + t * (math.log(b2) - math.log(b1))), "="
    return None, "non-monotone"

def closest_curve(cs, size_b, gpu):
    cand = [(abs(s - size_b), m, pts) for (m, g), (s, pts) in cs.items() if gpu in g]
    if not cand: return None, None
    d, m, pts = min(cand, key=lambda x: x[0]); return m, pts

def run(dc_rows, dev_rows, gpus=("H100", "B200")):
    cs = curves(dc_rows); out = []
    for d in dev_rows:
        for g in gpus:
            m, pts = closest_curve(cs, float(d["model_size_b"]), g)
            if not pts: continue
            v, rel = cstar(pts, float(d["j_per_token"]))
            out.append({"device_class": d["device_class"], "model_size_b": d["model_size_b"], "boundary": d["boundary"],
                        "device_j_per_token": d["j_per_token"], "gpu": g, "cloud_model": m,
                        "c_star": None if v is None else round(v, 1), "relation": rel, "source": d.get("source", "")})
    return out

def read(p): return list(csv.DictReader(open(p)))

def selftest():
    # synthetic cloud: J/token = 1.6 / batch^0.75 on H100; 8B model
    dc = [{"model_id": "m8b", "gpu_model": "H100", "max_num_seqs": b, "energy_per_token_joules": 1.6 / b ** 0.75,
           "total_params_billions": 8.0} for b in (1, 2, 4, 8, 16, 32, 64, 128, 256)]
    dc += [{"model_id": "m1b", "gpu_model": "H100", "max_num_seqs": b, "energy_per_token_joules": 0.4 / b ** 0.75,
            "total_params_billions": 1.2} for b in (1, 8, 64, 256)]
    dev = [{"device_class": "laptop", "model_size_b": 7.6, "j_per_token": 1.6 / 16 ** 0.75, "boundary": "chip"},
           {"device_class": "phone", "model_size_b": 1.0, "j_per_token": 0.5, "boundary": "soc"},
           {"device_class": "tiny", "model_size_b": 1.0, "j_per_token": 0.0001, "boundary": "soc"}]
    r = {x["device_class"]: x for x in run(dc, dev, gpus=("H100",))}
    assert r["laptop"]["cloud_model"] == "m8b" and abs(r["laptop"]["c_star"] - 16) < 0.2 and r["laptop"]["relation"] == "=", r
    assert r["phone"]["cloud_model"] == "m1b" and r["phone"]["relation"] == "<=", r     # loses even at batch 1
    assert r["tiny"]["relation"] == ">=" and r["tiny"]["c_star"] == 256, r             # wins past largest batch
    print("selftest PASS:", {k: (v["c_star"], v["relation"]) for k, v in r.items()})

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--dc"); ap.add_argument("--device"); ap.add_argument("--out", default="breakeven.csv")
    ap.add_argument("--selftest", action="store_true"); a = ap.parse_args()
    if a.selftest: sys.exit(selftest())
    rows = run(read(a.dc), read(a.device))
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"wrote {len(rows)} rows to {a.out}")
