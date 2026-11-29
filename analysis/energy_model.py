"""(1) Per-variant additive model: E(L,O) = E_prefill(L) + O * e_decode(context); checked against measured combined runs.
(2) Global predictor across variants (XGBoost, KNN), evaluated on held-out variants (GroupKFold)."""
import sys, json
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from xgboost import XGBRegressor
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
D = sys.argv[1] if len(sys.argv) > 1 else "data/derived"
S = pd.read_csv(f"{D}/A_summary.csv")
res = []
for v, g in S.groupby("variant"):
    pf = g[g.kind == "prefill"].sort_values("L"); dc = g[g.kind == "decode"].sort_values("L"); cb = g[g.kind == "combo"]
    if len(pf) < 3 or len(dc) < 2: continue
    cp = np.polyfit(pf.L, pf.E_J, 2)                       # prefill energy vs prompt length (attention adds an L^2 term)
    ed = np.polyfit(dc.L, dc.E_J / dc.O, 1)               # decode energy per token vs context depth
    for r in cb.itertuples():
        pred = np.polyval(cp, r.L) + r.O * np.polyval(ed, r.L + r.O / 2)
        res.append(dict(variant=v, L=r.L, O=r.O, measured_J=r.E_J, predicted_J=pred, err_pct=100 * (pred - r.E_J) / r.E_J))
R = pd.DataFrame(res); R.to_csv(f"{D}/additive_check.csv", index=False)
out = {"additive_model_MAPE_pct": float(R.err_pct.abs().mean()) if len(R) else None, "additive_n": len(R)}
# global predictor on all A rows
X = S.copy(); X["log_L"] = np.log2(X.L); X["log_O"] = np.log2(X.O)
X = pd.get_dummies(X, columns=["family", "kind"], dtype=float)
feats = ["params_b", "bits", "log_L", "log_O"] + [c for c in X.columns if c.startswith("family_") or c.startswith("kind_")]
y = np.log(X.E_J.values); groups = X.variant.values
if X.variant.nunique() >= 3:
    for name, mk in [("xgboost", lambda: XGBRegressor(n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.9)),
                     ("knn", lambda: make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=3))),
                     ("ridge", lambda: make_pipeline(StandardScaler(), Ridge(alpha=1.0))),
                     ("random_forest", lambda: RandomForestRegressor(n_estimators=400, min_samples_leaf=2, random_state=0))]:
        pred = np.zeros_like(y)
        for tr, te in GroupKFold(n_splits=min(5, X.variant.nunique())).split(X, y, groups):
            m = mk(); m.fit(X.iloc[tr][feats], y[tr]); pred[te] = m.predict(X.iloc[te][feats])
        Et, Ep = np.exp(y), np.exp(pred)
        out[f"{name}_heldout_MAPE_pct"] = float(np.mean(np.abs(Ep - Et) / Et) * 100)
        out[f"{name}_heldout_R2_log"] = float(1 - np.sum((pred - y) ** 2) / np.sum((y - y.mean()) ** 2))
json.dump(out, open(f"{D}/energy_model_metrics.json", "w"), indent=1); print(out)
