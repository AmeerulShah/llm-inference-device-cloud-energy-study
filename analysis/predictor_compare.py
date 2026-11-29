"""Like-for-like comparison of energy predictors on unseen models.
Target: measured energy of every block-A run (prefill, decode, combined). Same rows, same splits for every method.
Splits: leave-one-variant-out (other precisions of the same model stay in training) and leave-one-model-out (all precisions of the model held out).
Methods: physics model (energy_physics.py, architecture from config.json), XGBoost and random forest (features as in energy_model.py).
Output: data/derived/predictor_compare.csv"""
import sys, os
import numpy as np, pandas as pd
D = sys.argv[1] if len(sys.argv) > 1 else "data/derived"; CFG = sys.argv[2] if len(sys.argv) > 2 else "data/model_configs"
sys.argv = [sys.argv[0], D]; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import energy_physics as X; X.CFG = CFG
from xgboost import XGBRegressor
from sklearn.ensemble import RandomForestRegressor

S = pd.read_csv(f"{D}/A_summary.csv"); S = S[S.variant.map(X.has_cfg)].reset_index(drop=True)  # dense models with a config.json
S["model"] = S.variant.str.rsplit("-", n=1).str[0]
F = S.copy(); F["log_L"] = np.log2(F.L); F["log_O"] = np.log2(F.O)
F = pd.get_dummies(F, columns=["family", "kind"], dtype=float)
feats = ["params_b", "bits", "log_L", "log_O"] + [c for c in F.columns if c.startswith("family_") or c.startswith("kind_")]
y = S.E_J.values

def physics_pred(train_idx, test_idx):
    dec, pre, _ = X.build(S.iloc[train_idx]); cd, cp = X.fit(dec, 2), X.fit(pre, 2); out = []
    for r in S.iloc[test_idx].itertuples():
        a = X.arch(r.variant)
        if r.kind == "prefill": out.append(float(cp @ np.array(X.feats_prefill(a, r.bits, int(r.L)))))
        elif r.kind == "decode": out.append(float(r.O * (cd @ np.array(X.feats_decode(a, r.bits, int(r.L + r.O / 2))))))
        else: out.append(X.predict_combo(cd, cp, r))
    return np.array(out)

# Physics features for a fair ML baseline: the same architecture-derived quantities the physics model uses (prefill features, and O x decode features).
def phys_feats(r):
    a = X.arch(r.variant); z = [0.0] * 4
    if r.kind == "prefill": return list(X.feats_prefill(a, r.bits, int(r.L))) + z
    dec = [r.O * v for v in X.feats_decode(a, r.bits, int(r.L + r.O / 2))]
    return (z if r.kind == "decode" else list(X.feats_prefill(a, r.bits, int(r.L)))) + dec
PF = pd.DataFrame([phys_feats(r) for r in S.itertuples()], columns=[f"phys{i}" for i in range(8)])
F = pd.concat([F.reset_index(drop=True), PF], axis=1); pfeats = feats + list(PF.columns)
def ml_pred(mk, cols=None):
    cols = cols or feats
    def f(train_idx, test_idx):
        m = mk(); m.fit(F.iloc[train_idx][cols], np.log(y[train_idx])); return np.exp(m.predict(F.iloc[test_idx][cols]))
    return f

METHODS = {"physics": physics_pred,
           "xgboost": ml_pred(lambda: XGBRegressor(n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.9, random_state=0)),
           "random_forest": ml_pred(lambda: RandomForestRegressor(n_estimators=400, random_state=0)),
           "xgboost_physics_features": ml_pred(lambda: XGBRegressor(n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.9, random_state=0), pfeats)}
rows = []
for split in ("variant", "model"):
    for name, fn in METHODS.items():
        pred = np.full(len(S), np.nan)
        for g in S[split].unique():
            te = np.where(S[split] == g)[0]; tr = np.where(S[split] != g)[0]; pred[te] = fn(tr, te)
        ape = np.abs(pred / y - 1)
        for kind in ("all", "prefill", "decode", "combo"):
            m = np.ones(len(S), bool) if kind == "all" else (S.kind == kind).values
            rows.append(dict(split=f"leave-one-{split}-out", method=name, kind=kind, n=int(m.sum()), MAPE_pct=100 * ape[m].mean(), p90_APE_pct=100 * np.quantile(ape[m], 0.9), max_APE_pct=100 * ape[m].max()))
R = pd.DataFrame(rows); R.to_csv(f"{D}/predictor_compare.csv", index=False)
print(R[R.kind == "all"].round(1).to_string()); print(R.pivot_table(index=["split", "method"], columns="kind", values="MAPE_pct").round(1).to_string())
