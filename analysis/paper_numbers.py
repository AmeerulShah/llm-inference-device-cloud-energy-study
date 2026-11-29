"""Writes paper/numbers.tex and paper/tables/*.tex from data/derived. Every number in the paper comes from here (no hand-typed results).
Literature values (cited) are typed in the text with their citation; everything measured or computed by us is a macro.
Usage: python analysis/paper_numbers.py <derived_dir> <paper_dir>"""
import sys, os, json
import numpy as np, pandas as pd
D = sys.argv[1] if len(sys.argv) > 1 else "data/derived"; P = sys.argv[2] if len(sys.argv) > 2 else "paper"
os.makedirs(f"{P}/tables", exist_ok=True)
M = {}
def rd(f): return pd.read_csv(f"{D}/{f}")
def pc(x, nd=0): return f"{x:.{nd}f}\\%"
def fx(x, nd=1): return f"{x:.{nd}f}$\\times$"
def f(x, nd=2): return f"{x:.{nd}f}"
def rng(a, b, nd=0, unit=""): return f"{a:.{nd}f}--{b:.{nd}f}{unit}"

# ---------- campaign scope ----------
S = rd("A_summary.csv"); E = rd("E_summary.csv"); HE = rd("humaneval_scores.csv").set_index("variant").pass_at_1
M["NumVariantsAll"] = str(S.variant.nunique())
M["NumVariantsCampaign"] = str(S[~S.variant.isin(["Qwen3-30B-A3B-Instruct-2507-4bit", "Qwen3-8B-4bit", "Meta-Llama-3.1-8B-Instruct-bf16", "gpt-oss-20b-MXFP4-Q8"])].variant.nunique())
M["NumModels"] = str(S.variant.str.rsplit("-", n=1).str[0].str.replace("-MXFP4", "").nunique())
M["NumQualityVariants"] = str(E.variant.nunique())
M["MedianCV"] = pc(S.cv_pct.median(), 1)
M["NumMeasurementRows"] = f"{len(rd('A_runs.csv')):,}".replace(",", "{,}")

# ---------- RQ1 characterization ----------
d = S[(S.kind == "decode") & (S.L == 512)].copy(); d["jt"] = d.E_J / d.O
share = 100 * d.E_dram_J / (d.E_cpu_J + d.E_gpu_J + d.E_dram_J)
M["DecodeDramShareMin"], M["DecodeDramShareMax"] = pc(share.min()), pc(share.max())
p = S[(S.kind == "prefill") & (S.L == 2048)]
M["PrefillGpuShareMin"] = pc((100 * p.E_gpu_J / (p.E_cpu_J + p.E_gpu_J + p.E_dram_J)).min())
ll = S[(S.variant == "Meta-Llama-3.1-8B-Instruct-4bit") & (S.kind == "decode")].set_index("L")
M["LlamaDecodeShort"], M["LlamaDecodeLong"] = f(ll.loc[512].E_J / ll.loc[512].O), f(ll.loc[32768].E_J / ll.loc[32768].O)
M["LlamaDecodeLongRatio"] = fx((ll.loc[32768].E_J / ll.loc[32768].O) / (ll.loc[512].E_J / ll.loc[512].O))
d["model"] = d.variant.str.rsplit("-", n=1).str[0]
pv = d.pivot_table(index="model", columns="prec", values="jt")
r8 = (pv["8bit"] / pv["4bit"]).dropna(); rb = (pv["bf16"] / pv["4bit"]).dropna()
M["EightBitCost"], M["BfSixteenCost"] = fx(r8.median()), fx(rb.median())
M["EightBitCostMin"], M["EightBitCostMax"] = fx(r8.min()), fx(r8.max())
C = rd("C_summary.csv"); M["CacheRatioMin"], M["CacheRatioMax"] = fx(C.energy_ratio_uncached_over_cached.min()), fx(C.energy_ratio_uncached_over_cached.max())
DC = rd("device_concurrency.csv").set_index("model")
l8 = DC.loc["Meta-Llama-3.1-8B-Instruct-4bit"]; M["BatchGainEight"] = fx(l8["1.0"] / l8["8.0"]); M["BatchGainMax"] = fx(l8["1.0"] / l8[["8.0", "16.0", "32.0", "64.0"]].min())
G = rd("G_runs.csv"); g2 = G[(G.part == "G2") & (G.kind == "iter")]
M["SustainTpsStart"], M["SustainTpsEnd"] = f(g2.gen_tps.iloc[0], 1), f(g2.gen_tps.iloc[-1], 1)
t = g2.temp.apply(lambda s: eval(s)["t_max"] if isinstance(s, str) else np.nan); M["SustainTempStart"], M["SustainTempEnd"] = f(t.iloc[0], 0), f(t.iloc[-1], 0)
M["SustainMinutes"] = f((g2.t.iloc[-1] - g2.t.iloc[0]) / 60, 0)
G3 = rd("g3_summary.csv"); g3 = G3.pivot(index="model", columns="mode", values=["acc", "E_J"])
er = g3["E_J"]["think"] / g3["E_J"]["nothink"]; da = 100 * (g3["acc"]["think"] - g3["acc"]["nothink"])
M["ThinkCostMin"], M["ThinkCostMax"] = fx(er.min()), fx(er.max()); M["ThinkGainMin"], M["ThinkGainMax"] = f(da.min(), 1), f(da.max(), 1)
RC = rd("runtime_compare.csv"); gp = RC[RC.gpu_layers == 99].ratio_llamacpp_over_mlx; cp = RC[RC.gpu_layers == 0].ratio_llamacpp_over_mlx
M["LlamaCppGpuMin"], M["LlamaCppGpuMax"] = fx(gp.min(), 2), fx(gp.max(), 2); M["LlamaCppCpuMin"], M["LlamaCppCpuMax"] = fx(cp.min()), fx(cp.max())
moe = d[d.variant == "Qwen3-30B-A3B-Instruct-2507-4bit"].jt.iloc[0]; M["MoeDecodeJ"] = f(moe)
q = E.pivot_table(index="variant", columns="ds", values="acc")
M["MoeGsm"], M["MoeMmlu"], M["MoeHumaneval"] = pc(100 * q.loc["Qwen3-30B-A3B-Instruct-2507-4bit", "gsm8k"], 1), pc(100 * q.loc["Qwen3-30B-A3B-Instruct-2507-4bit", "mmlu"], 1), pc(100 * HE["Qwen3-30B-A3B-Instruct-2507-4bit"], 1)
pp = S[(S.kind == "prefill") & (S.L == 2048)].set_index("variant"); dd = S[(S.kind == "decode") & (S.L == 512)].set_index("variant")
rr = (dd.E_J / dd.O) / (pp.E_J / pp.L); M["DecodeOverPrefillMin"], M["DecodeOverPrefillMax"] = f(rr.min(), 0), f(rr.max(), 0)
M["QwenSevenDecodeJ"] = f(d[d.variant == "Qwen2.5-7B-Instruct-4bit"].jt.iloc[0]); M["QwenOneFiveDecodeJ"] = f(d[d.variant == "Qwen2.5-1.5B-Instruct-4bit"].jt.iloc[0])

# ---------- device boundary (block H) ----------
H = [json.loads(l) for l in open(os.path.join(os.path.dirname(D), "raw", "blockH.jsonl"))]; H = [r for r in H if r.get("block") == "H"]
ph = {}
for r in H:
    a = ph.setdefault(r["phase"], [r["t"] - r["wall_s"], r["t"]]); a[0] = min(a[0], r["t"] - r["wall_s"]); a[1] = max(a[1], r["t"])
snaps = sorted({r["sys"]["UpdateTime"]: r["sys"] for r in H if r.get("sys", {}).get("UpdateTime")}.values(), key=lambda s: s["UpdateTime"])
def sysW(p):
    t0, t1 = ph[p]; x = [s for s in snaps if t0 + 65 <= s["UpdateTime"] <= t1]; a, b = x[0], x[-1]
    return (b["AccumulatedSystemLoad"] - a["AccumulatedSystemLoad"]) / (b["SystemLoadAccumulatorCount"] - a["SystemLoadAccumulatorCount"]) / 1000
def chipW(p):
    rs = [r for r in H if r["phase"] == p]; return sum(sum(r["energy_mj"][k] for k in ("cpu", "gpu", "dram", "ane")) for r in rs) / 1000 / sum(r["wall_s"] for r in rs)
isys = np.mean([sysW(p) for p in ("idle1", "idle2", "idle3")]); ichip = np.mean([chipW(p) for p in ("idle1", "idle2", "idle3")])
kd = (sysW("decode") - isys) / (chipW("decode") - ichip); kp = (sysW("prefill") - isys) / (chipW("prefill") - ichip)
M["DevKDecode"], M["DevKPrefill"], M["DevK"] = f(kd), f(kp), f((kd + kp) / 2)
M["ChipShareOfSystem"] = pc(100 / ((kd + kp) / 2))
H2 = [json.loads(l) for l in open(os.path.join(os.path.dirname(D), "raw", "blockH2.jsonl"))]; H2 = [r for r in H2 if r.get("block") == "H"]
def kap(H):
    ph = {}
    for r in H:
        a = ph.setdefault(r["phase"], [r["t"] - r["wall_s"], r["t"]]); a[0] = min(a[0], r["t"] - r["wall_s"]); a[1] = max(a[1], r["t"])
    sn = sorted({r["sys"]["UpdateTime"]: r["sys"] for r in H if r.get("sys", {}).get("UpdateTime")}.values(), key=lambda s: s["UpdateTime"])
    def sw(p):
        t0, t1 = ph[p]; x = [s for s in sn if t0 + 65 <= s["UpdateTime"] <= t1]; a, b = x[0], x[-1]
        return (b["AccumulatedSystemLoad"] - a["AccumulatedSystemLoad"]) / (b["SystemLoadAccumulatorCount"] - a["SystemLoadAccumulatorCount"]) / 1000
    def cw(p):
        rs = [r for r in H if r["phase"] == p]; return sum(sum(r["energy_mj"][k] for k in ("cpu", "gpu", "dram", "ane")) for r in rs) / 1000 / sum(r["wall_s"] for r in rs)
    i_s = np.mean([sw(p) for p in ("idle1", "idle2", "idle3")]); i_c = np.mean([cw(p) for p in ("idle1", "idle2", "idle3")])
    return (sw("decode") - i_s) / (cw("decode") - i_c), (sw("prefill") - i_s) / (cw("prefill") - i_c)
kd2, kp2 = kap(H2); assert abs(kap(H)[0] - kd) < 1e-9
M["DevKTwoDecode"], M["DevKTwoPrefill"] = f(kd2), f(kp2)
M["DevKSpread"] = pc(np.ceil(max(abs(x - (kd + kp) / 2) / ((kd + kp) / 2) for x in (kd, kp, kd2, kp2)) * 1000) / 10)
M["SysWDecode"], M["SysWPrefill"], M["ChipWDecode"], M["ChipWPrefill"], M["SysWIdle"] = f(sysW("decode"), 1), f(sysW("prefill"), 1), f(chipW("decode"), 1), f(chipW("prefill"), 1), f(isys, 1)

# ---------- RQ2 predictor ----------
PC = rd("predictor_compare.csv"); a = PC[PC.kind == "all"].set_index(["split", "method"]).MAPE_pct
M["PhysLomo"], M["XgbLomo"], M["RfLomo"] = pc(a["leave-one-model-out", "physics"], 1), pc(a["leave-one-model-out", "xgboost"], 1), pc(a["leave-one-model-out", "random_forest"], 1)
M["PhysLovo"], M["XgbLovo"], M["RfLovo"] = pc(a["leave-one-variant-out", "physics"], 1), pc(a["leave-one-variant-out", "xgboost"], 1), pc(a["leave-one-variant-out", "random_forest"], 1)
M["XgbPhysLomo"] = pc(a["leave-one-model-out", "xgboost_physics_features"], 1)
M["PhysLomoVsXgb"] = fx(a["leave-one-model-out", "xgboost"] / a["leave-one-model-out", "physics"])
em = json.load(open(f"{D}/energy_model_metrics.json")); M["AdditiveErr"] = pc(em["additive_model_MAPE_pct"], 1)
PS = rd("pareto_selection.csv"); ps = PS[PS.front == "front3d"]
M["ParetoPrec"], M["ParetoRec"] = f(ps.precision.mean()), f(ps.recall.mean()); M["ParetoPrecMin"], M["ParetoRecMin"] = f(ps.precision.min()), f(ps.recall.min())
PK = rd("pareto_picks.csv"); pk = PK[PK.same.notna()]; M["PicksSame"], M["PicksTotal"] = str(int(pk.same.astype(bool).sum())), str(len(pk))
mn = pk[pk.pick == "min_energy_at_cloud_quality"]; M["MinPicksSame"], M["MinPicksTotal"] = str(int(mn.same.astype(bool).sum())), str(len(mn))
cl = PK[PK.pick == "min_energy_at_cloud_quality"].set_index("trace").E_J; rn = PK[PK.pick == "random_at_cloud_quality"].set_index("trace").E_J
dev_only = PK[PK.pick == "min_energy_at_cloud_quality"].set_index("trace").option != "cloud"
sv = (100 * (1 - cl / rn))[dev_only]; M["RandomSaveMin"], M["RandomSaveMax"] = pc(sv.min()), pc(sv.max())
LR = rd("live_replay_summary.csv").set_index("Unnamed: 0")
M["LiveEnergyMape"], M["LiveTimeMape"], M["LiveEnergyBias"] = pc(LR.loc["all", "E_MAPE"], 1), pc(LR.loc["all", "T_MAPE"], 1), pc(LR.loc["all", "E_bias"], 1)
M["LivePairs"] = str(int(LR.loc["all", "n"])); M["LivePhysMape"] = pc(LR.loc["all", "Phys_MAPE"], 1)
tr = LR.loc[[i for i in LR.index if i in ("azure2024_chat", "azure2024_code", "azure2024_code_prefix80", "burstgpt", "copilot2026", "tracelab_claude", "tracelab_codex")]]
M["LiveTraceMin"], M["LiveTraceMax"] = pc(tr.E_MAPE.min(), 1), pc(tr.E_MAPE.max(), 1)
LP = rd("live_replay_policies.csv"); M["LivePolicyGap"] = f((LP.saving_vs_cloud_measured_pct - LP.saving_vs_cloud_predicted_pct).abs().max(), 1)

# ---------- RQ3 device vs cloud ----------
SM = rd("same_model.csv")
dense = SM[SM.model.str.contains("dense; cloud bf16") & (SM.device_boundary == "chip")].breakeven_num
M["DenseChipBeMin"], M["DenseChipBeMax"] = f(dense.min(), 0), f(dense.max(), 0)
mq = SM[SM.model.str.startswith("Qwen3-30B") & (SM.device_boundary == "system")].set_index("gpu").breakeven_num
M["MoeSysBeHundred"], M["MoeSysBeBTwo"] = f(mq["H100"], 0), f(mq["B200"], 0)
go = SM[SM.model.str.startswith("gpt-oss") & (SM.device_boundary == "chip")].set_index("gpu").breakeven_num
M["GptossChipBeHundred"], M["GptossChipBeBTwo"] = f(go["H100"], 0), f(go["B200"], 0)
bf = SM[SM.model.str.contains("both bf16") & (SM.device_boundary == "chip") & (SM.gpu == "H100")].iloc[0]
M["BfDeviceJ"], M["BfCloudJEight"] = f(bf.device_J_tok), f(bf.cloud_J_tok_8)
ls = SM[SM.model.str.startswith("Llama 3.1 8B (dense; cloud") & (SM.gpu == "H100")].set_index("device_boundary")
M["LlamaChipJ"], M["LlamaSysJ"], M["CloudJEight"], M["CloudJSixtyFour"] = f(ls.loc["chip", "device_J_tok"]), f(ls.loc["system", "device_J_tok"]), f(ls.loc["chip", "cloud_J_tok_8"]), f(ls.loc["chip", "cloud_J_tok_64"])
GN = rd("device_gain_needed.csv").set_index(["gpu", "concurrency", "device_boundary"]).device_gain_needed_x
M["GainSysSixtyFour"], M["GainSysTwoFiftySix"] = fx(GN["H100", 64, "system"]), fx(GN["H100", 256, "system"])
M["GainChipSixtyFour"], M["GainBTwoSysSixtyFour"] = fx(GN["H100", 64, "chip"]), fx(GN["B200", 64, "system"])
V = rd("verdict.csv"); vs = V[V.dev_k > 1].set_index(["trace", "cloud"]).saving_pct; vc = V[V.dev_k == 1].set_index(["trace", "cloud"]).saving_pct
V["hw"] = (V.saving_hi - V.saving_lo) / 2; V["hwmax"] = np.maximum(V.saving_hi - V.saving_pct, V.saving_pct - V.saving_lo)
hi = V[V.cloud != "h100_load8"].hwmax.max(); M["CiHighLoad"] = f(np.ceil(hi * 10) / 10, 1)
M["CiEightSys"] = f(np.ceil(V[(V.cloud == "h100_load8") & (V.dev_k > 1)].hwmax.max() * 10) / 10, 1); M["CiEightChip"] = f(np.ceil(V[(V.cloud == "h100_load8") & (V.dev_k == 1)].hwmax.max() * 10) / 10, 1)
chat = ["azure2024_chat", "burstgpt"]; agents = ["copilot2026", "tracelab_claude", "tracelab_codex"]
M["CodeSysEight"], M["CodeChipEight"] = pc(vs["azure2024_code", "h100_load8"], 1), pc(vc["azure2024_code", "h100_load8"], 1)
M["ChatSysEightMin"], M["ChatSysEightMax"] = pc(min(vs[t, "h100_load8"] for t in chat), 1), pc(max(vs[t, "h100_load8"] for t in chat), 1)
M["ChatChipEightMin"], M["ChatChipEightMax"] = pc(min(vc[t, "h100_load8"] for t in chat)), pc(max(vc[t, "h100_load8"] for t in chat))
M["AgentSysEightMax"], M["AgentChipEightMax"] = pc(max(vs[t, "h100_load8"] for t in agents), 1), pc(max(vc[t, "h100_load8"] for t in agents), 1)
M["SysSixtyFourMax"] = pc(max(vs[t, s_] for t in names_all for s_ in ("h100_load64", "h100_load256", "fleet_calibrated")), 1) if (names_all := chat + agents + ["azure2024_code"]) else ""
M["ChipSixtyFourMax"] = pc(max(vc[t, "h100_load64"] for t in names_all), 1); M["FleetChipMax"] = pc(max(vc[t, "fleet_calibrated"] for t in names_all), 1)
VQ = rd("verdict_qtol0.05.csv").set_index(["dev_k", "cloud", "trace"]).saving_pct; VB = V.set_index(["dev_k", "cloud", "trace"]).saving_pct
dq = (VQ - VB)[VQ.index.get_level_values(0) > 1]; M["QtolMaxDelta"] = f(dq.abs().max(), 1)
M["QtolHighLoadMax"] = pc(VQ[(VQ.index.get_level_values(0) > 1) & VQ.index.get_level_values(1).isin(["h100_load64", "h100_load256", "fleet_calibrated"])].max(), 1)
V15 = rd("verdict_slo15.csv"); v15 = V15[V15.dev_k == 1].set_index(["trace", "cloud"]).saving_pct; M["CodeChipEightSloFifteen"] = pc(v15["azure2024_code", "h100_load8"], 1)
RM = rd("request_map.csv")
M["MapSysMax"] = f(RM[RM.dev_k > 1].breakeven_load.max(), 0); M["MapChipMax"] = f(RM[RM.dev_k == 1].breakeven_load.max(), 0)
TS = rd("trace_stats.csv").set_index("trace")
LB = 0.077 * 1.8; M["BatchOneLo"], M["BatchOneHi"] = f(LB * 17, 1), f(LB * 72, 1)  # LLM-PowerTrace 17-72x batching gain from 1 to 256 applied to ML.ENERGY Llama 3.1 8B H100 at 256
M["TotalRequests"] = f(TS.requests.sum() / 1e6, 1) + "M"; M["NumTraces"] = str(len(TS))
M["FitCopilot"], M["FitClaudeCode"], M["FitCodex"] = pc(TS.loc["copilot2026", "fits_32k_pct"]), pc(TS.loc["tracelab_claude", "fits_32k_pct"]), pc(TS.loc["tracelab_codex", "fits_32k_pct"])
ag = TS[TS.task == "agent"].cached_share_pct; M["AgentCacheMin"], M["AgentCacheMax"] = pc(ag.min()), pc(ag.max())
QS = rd("quality_stats.csv").set_index("variant")
for v, k, t in (("Qwen2.5-7B-Instruct-8bit", "ChatPick", "chat"), ("Qwen2.5-3B-Instruct-8bit", "CodePick", "code"), ("Qwen3-30B-A3B-Instruct-2507-4bit", "MoeChat", "chat")):
    M[f"{k}Diff"] = f(100 * QS.loc[v, f"{t}_diff_vs_ref"], 1); M[f"{k}Lo"] = f(100 * QS.loc[v, f"{t}_diff_lo"], 1); M[f"{k}Hi"] = f(100 * QS.loc[v, f"{t}_diff_hi"], 1)
CL = rd("code_latency.csv"); c9 = CL[(CL.prefix_cached_share == 0.9) & (CL.slo_p90_s == 2.0)].iloc[0]; c0 = CL[(CL.prefix_cached_share == 0.0) & (CL.slo_p90_s == 15.0)].iloc[0]
M["CodeNoReuseP"], M["CodeReuseMedian"], M["CodeCloudMedian"] = f(c0.device_p90_s, 1), f(c9.device_median_s, 2), f(c9.cloud_median_s, 2)
M["CodeReuseChipSave"] = pc(c9.saving_pct, 1); c8 = CL[(CL.prefix_cached_share == 0.8) & (CL.slo_p90_s == 2.0)].iloc[0]; M["CodeReuseEightyChipLoss"] = pc(-c8.saving_pct, 1)

# ---------- RQ4 robustness ----------
for fn, k in (("robustness_system.csv", "Sys"), ("robustness.csv", "Chip")):
    RB = rd(fn).set_index("trace")
    M[f"Mc{k}ChatMax"] = pc(100 * RB.loc[chat, "p_device_saves"].max()); M[f"Mc{k}Code"] = pc(100 * RB.loc["azure2024_code", "p_device_saves"])
    M[f"Mc{k}AgentMax"] = pc(100 * RB.loc[agents, "p_device_saves"].max()); M[f"Mc{k}Max"] = pc(100 * RB.p_device_saves.max())
M["McDraws"] = str(int(RB.draws.iloc[0]))

# ---------- write macros ----------
lines = ["% Generated by analysis/paper_numbers.py -- do not edit by hand."]
for k, v in M.items(): lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")
open(f"{P}/numbers.tex", "w").write("\n".join(lines) + "\n"); print("\n".join(lines))

# ---------- tables ----------
def tab(name, body): open(f"{P}/tables/{name}.tex", "w").write(body)
# verdict table: rows = request class, cols = cloud scenario, chip / system
names = {"azure2024_chat": "Chat (Azure 2024)", "burstgpt": "Chat (BurstGPT)", "azure2024_code": "Code completion (Azure 2024)", "copilot2026": "Agent turns (Copilot)",
         "tracelab_claude": "Agent turns (Claude Code)", "tracelab_codex": "Agent turns (Codex)"}
sc = [("h100_load8", "H100, 8"), ("h100_load64", "H100, 64"), ("h100_load256", "H100, 256"), ("fleet_calibrated", "Fleet")]
rows = []
for t, n in names.items():
    cells = [f"{vc[t, s]:.1f} / {vs[t, s]:.1f}" for s, _ in sc]; rows.append(n + " & " + " & ".join(cells) + " \\\\")
tab("verdict", "\\begin{tabular}{l" + "c" * len(sc) + "}\n\\toprule\nRequest class & " + " & ".join(h for _, h in sc) + " \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
# same-model table
rows = []
for m_, g in SM.groupby("model", sort=False):
    gi = g.set_index(["gpu", "device_boundary"])
    def cell(gpu, b): r = gi.loc[(gpu, b)]; return f"{r.breakeven} [{r.breakeven_beta1}, {r.breakeven_beta2_4}]"
    rows.append(f"{m_} & {g[g.device_boundary == 'chip'].device_J_tok.iloc[0]:.2f} & {g[g.device_boundary == 'system'].device_J_tok.iloc[0]:.2f} & {cell('H100', 'chip')} & {cell('H100', 'system')} & {cell('B200', 'chip')} & {cell('B200', 'system')} \\\\")
tab("same_model", "\\begin{tabular}{lcccccc}\n\\toprule\nModel (precision) & \\multicolumn{2}{c}{Mac J/token} & \\multicolumn{2}{c}{Break-even, H100} & \\multicolumn{2}{c}{Break-even, B200} \\\\\n & chip & system & chip & system & chip & system \\\\\n\\midrule\n" + "\n".join(rows).replace("<", "$<$").replace(">", "$>$") + "\n\\bottomrule\n\\end{tabular}\n")
# predictor table
pv = PC.pivot_table(index=["split", "method"], columns="kind", values="MAPE_pct")
rows = [f"{sp.replace('leave-one-', '').replace('-out', ' held out')} & {dict(physics='Physics model', xgboost='XGBoost', random_forest='Random forest', xgboost_physics_features='XGBoost + physics features').get(me, me)} & {r['all']:.1f} & {r['prefill']:.1f} & {r['decode']:.1f} & {r['combo']:.1f} \\\\" for (sp, me), r in pv.iterrows()]
tab("predictor", "\\begin{tabular}{llcccc}\n\\toprule\nSplit & Method & All & Prefill & Decode & Combined \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
# traces table
tn = {"azure2024": "Azure LLM inference 2024", "burstgpt": "BurstGPT", "copilot2026": "Copilot agent 2026", "tracelab_claude": "TraceLab Claude Code", "tracelab_codex": "TraceLab Codex"}
rows = []
for t, r in TS.iterrows():
    rows.append(f"{t.replace('_', ' ')} & {r.task} & {r.requests/1e6:.2f} & {int(r.median_prompt):,} & {int(r.median_output):,} & {r.fits_32k_pct:.1f} & {r.cached_share_pct:.1f} \\\\".replace(",", "{,}"))
tab("traces", "\\begin{tabular}{llrrrrr}\n\\toprule\nTrace & Class & Requests (M) & Median prompt & Median output & Fits 32K (\\%) & Cached (\\%) \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
print("tables:", os.listdir(f"{P}/tables"))
