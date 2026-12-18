"""Add measured network transfer bytes to the measured-only comparison.

Cloud placement sends the request upstream and the answer downstream; device placement sends nothing.
Bytes per request = up_overhead + B_IN * prompt_tokens + down_overhead + b_out * output_tokens, where
up/down overheads and b_out are fitted from data/derived/wire_bytes_*.csv (measured on two OpenAI-compatible servers),
B_IN is the prompt text bytes per token measured in the same runs. Energy = intensity (J/B) x bytes.
Intensities: 0 (power-model view: traffic-independent network power, Mytton et al. 2024), 0.06 kWh/GB
(fixed-line average for 2015, Aslan et al. 2018; falling since) and 0.14 kWh/GB (mobile average used in industry methodology).
Device boundary = chip counters, cloud boundary = measured GPU energy (as in measured_only.py).

Usage: python analysis/network_sensitivity.py data/derived data/derived/network_sensitivity.csv data/traces/reduced/*.csv.gz
"""
import glob, os, sys, numpy as np, pandas as pd

derived, out, traces = sys.argv[1], sys.argv[2], sys.argv[3:]
os.environ['E_IN_PER_B'] = '0'
sys.argv = [sys.argv[0], derived]; sys.path.insert(0, 'analysis')
import policy as P

P.NET_J_PER_TOKEN = 0.0; P.E_IN_PER_B = 0.0; P.DEV_K = 1.0
P.CLOUD.update({f'gpu_load{n}': dict(load=n, boundary=1.0, util=1.0) for n in (8, 64, 256)})

# ---- wire model from measurements ----
W = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(derived, 'wire_bytes_*.csv'))], ignore_index=True)
fmt = {}
for (rt, s), g in W.groupby(['runtime', 'stream']):
    b, a = np.polyfit(g.out_tokens, g.down_bytes, 1)
    fmt[(rt, int(s))] = dict(b_out=b, down0=a, n=len(g), tokens=int(g.out_tokens.sum()),
                            text_b_per_tok=g.text_bytes.sum() / g.out_tokens.sum())
UP0 = float(W.up_bytes.mean())          # request line + headers + JSON wrapper + short prompt (bytes)
B_IN = float(W.text_bytes.sum() / W.out_tokens.sum())   # text bytes per token (prompt text uses the same tokenizer)
pd.DataFrame([dict(runtime=k[0], stream=k[1], **v) for k, v in fmt.items()]).to_csv(
    os.path.join(derived, 'wire_model.csv'), index=False)
print('wire model', fmt, 'UP0', UP0, 'B_IN', B_IN)

KWH_GB = {'power_model_0': 0.0, 'fixed_0.06': 0.06, 'mobile_0.14': 0.14}
J_PER_B = {k: v * 3.6e6 / 1e9 for k, v in KWH_GB.items()}

def net_bytes(L, O, f):
    return UP0 + B_IN * L + f['down0'] + f['b_out'] * O

tr = pd.concat([P.load_trace(t, n=1500) for t in traces], ignore_index=True)
tr['CachedTokens'] = tr.get('CachedTokens', 0); tr['CachedTokens'] = tr.CachedTokens.fillna(0).astype(int)

def options(task, L, O, cc, sc, jpb, f):
    cq = P.cloud_q(sc, task)
    ce, ct = P.cloud(sc, L, O, cc, task, cq - P.QTOL)
    ce += jpb * net_bytes(L, O, f)
    loc = []
    for v in P.LOC:
        if L > P.LOC[v]['maxL'] or np.isnan(P.qual(v, task)): continue
        e, t = P.local(v, L, O, cc)
        if t <= P.SLO[task]['t'] and P.qual(v, task) >= cq - P.QTOL - 1e-9: loc.append(e)
    return ce, (min(loc) if loc else None)

rows = []
for (rt, s), f in fmt.items():
    for iname, jpb in J_PER_B.items():
        if jpb == 0 and (rt, s) != sorted(fmt)[0]: continue  # intensity 0 is format-independent
        for sc in ('gpu_load8', 'gpu_load64', 'gpu_load256'):
            for name, g in tr.groupby('trace'):
                ed = em = ec = 0.0; dl = ml = 0; netj = 0.0
                for r in g.itertuples():
                    L, O, cc = int(r.ContextTokens), int(r.GeneratedTokens), int(r.CachedTokens)
                    ce, le = options(r.task, L, O, cc, sc, jpb, f)
                    d = le if le is not None else ce
                    m = min(ce, le) if le is not None else ce
                    ed += d; em += m; ec += ce; dl += le is not None; ml += (le is not None and le < ce)
                    netj += jpb * net_bytes(L, O, f)
                rows.append(dict(runtime=rt if jpb else 'any', stream=s if jpb else -1, intensity=iname, cloud=sc,
                                 trace=name, n=len(g), net_share_of_cloud=100 * netj / ec,
                                 devfirst_local_pct=100 * dl / len(g), rule_local_pct=100 * ml / len(g),
                                 save_vs_devfirst=100 * (1 - em / ed), save_vs_cloud=100 * (1 - em / ec)))
R = pd.DataFrame(rows); R.to_csv(out, index=False)
pd.set_option('display.width', 250)
print(R.groupby(['runtime', 'stream', 'intensity', 'cloud']).agg(
    net_share=('net_share_of_cloud', 'max'), sdf_min=('save_vs_devfirst', 'min'), sdf_max=('save_vs_devfirst', 'max'),
    scl_max=('save_vs_cloud', 'max'), rule_local_max=('rule_local_pct', 'max')).round(1).to_string())
