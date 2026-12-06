"""Table and macros for the placement comparison (load-aware rule vs device-first and cloud-only).
Usage: python analysis/devfirst_tables.py data/derived/devfirst.csv paper"""
import sys, pandas as pd
src, out = sys.argv[1], sys.argv[2]
D = pd.read_csv(src)
cls = {"azure2024_chat":"chat","burstgpt":"chat","azure2024_code":"code",
       "copilot2026":"agent","tracelab_claude":"agent","tracelab_codex":"agent"}
lab = {"azure2024_chat":"Azure chat","burstgpt":"BurstGPT","azure2024_code":"Azure code",
       "copilot2026":"Copilot agent","tracelab_claude":"Claude Code","tracelab_codex":"Codex"}
D["cls"] = D.trace.map(cls)
hi = D[D.cloud!="h100_load8"]; lo = D[D.cloud=="h100_load8"]
f = lambda x: f"{x:.0f}\\%"
m = {}
for c,n in [("chat","Chat"),("code","Code"),("agent","Agent")]:
    m[f"DF{n}HiMin"]=f(hi[hi.cls==c].save_vs_devfirst.min()); m[f"DF{n}HiMax"]=f(hi[hi.cls==c].save_vs_devfirst.max())
    m[f"DF{n}LoMin"]=f(lo[lo.cls==c].save_vs_devfirst.min()); m[f"DF{n}LoMax"]=f(lo[lo.cls==c].save_vs_devfirst.max())
m["DFCloudMax"]=f"{D.save_vs_cloud.max():.1f}\\%"
m["DFMinSaving"]=f"{min(D.save_vs_devfirst.min(),D.save_vs_cloud.min()):.1f}\\%"
m["DFChatLocal"]=f"{D[D.cls=='chat'].devfirst_local_pct.min():.0f}\\%"
m["DFRequests"]=f"{int(D[D.cloud=='fleet_calibrated'].n.sum()):,}".replace(",","{,}")
with open(f"{out}/numbers_devfirst.tex","w") as fh:
    for k,v in m.items(): fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
order=["azure2024_chat","burstgpt","azure2024_code","copilot2026","tracelab_claude","tracelab_codex"]
sc=["h100_load8","h100_load64","h100_load256","fleet_calibrated"]
rows=[]
for t in order:
    g=D[D.trace==t].set_index("cloud")
    rows.append(f"{lab[t]} & {g.devfirst_local_pct.iloc[0]:.0f} & "+" & ".join(f"{g.save_vs_devfirst[s]:.1f}" for s in sc)+f" & {g.save_vs_cloud.max():.1f} \\\\")
tab=("\\begin{tabular}{lrrrrrr}\\toprule\n"
     " & Device-first & \\multicolumn{4}{c}{Saving vs device-first (\\%)} & Saving vs \\\\\n"
     "\\cmidrule(lr){3-6}\n"
     "Trace & local (\\%) & 8 & 64 & 256 & Fleet & cloud-only (\\%) \\\\\\midrule\n"+"\n".join(rows)+"\n\\bottomrule\\end{tabular}\n")
open(f"{out}/tables/devfirst.tex","w").write(tab)
print(m)
