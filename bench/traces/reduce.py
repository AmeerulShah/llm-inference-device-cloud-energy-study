"""Reduce public LLM request traces to one row per model call (stdlib only).
Output columns: trace, task, session, idx, t_s, prompt, cached, output
  task: chat | code | agent;  cached: prompt tokens served from a prefix cache (0 if unknown);  t_s: seconds from trace start.
Usage: python reduce.py <traces_dir> <out_dir>"""
import csv, gzip, json, os, sys, tarfile, glob
from datetime import datetime

def ts(s):
    s = s.rstrip("Z")
    if "." in s:
        a, b = s.split("."); s = a + "." + b[:6]
    return datetime.fromisoformat(s).timestamp()

def out(path):
    f = gzip.open(path, "wt", newline=""); w = csv.writer(f); w.writerow(["trace", "task", "session", "idx", "t_s", "prompt", "cached", "output"]); return f, w

def azure(src, dst):
    for name, task in [("AzureLLMInferenceTrace_code_1week.csv", "code"), ("AzureLLMInferenceTrace_conv_1week.csv", "chat")]:
        p = os.path.join(src, name)
        if not os.path.exists(p): continue
        f, w = out(os.path.join(dst, f"azure2024_{task}.csv.gz")); t0 = None; n = 0
        with open(p, newline="") as g:
            for i, r in enumerate(csv.DictReader(g)):
                t = ts(r["TIMESTAMP"].replace(" ", "T")); t0 = t if t0 is None else t0
                w.writerow(["azure2024", task, "", i, round(t - t0, 3), r["ContextTokens"], 0, r["GeneratedTokens"]]); n += 1
        f.close(); print(name, n)

def burst(src, dst):
    parts = sorted(glob.glob(os.path.join(src, "BurstGPT_without_fails_*.csv")))
    if not parts: return
    f, w = out(os.path.join(dst, "burstgpt.csv.gz")); n = 0
    for p in parts:
        with open(p, newline="") as g:
            for r in csv.DictReader(g):
                task = "chat" if r["Log Type"].startswith("Conversation") else "api"
                w.writerow(["burstgpt", task, r["Model"], n, r["Timestamp"], r["Request tokens"], 0, r["Response tokens"]]); n += 1
    f.close(); print("burstgpt", n)

def tracelab(src, dst):
    p = os.path.join(src, "syfi_coding_trace.jsonl.gz")
    if not os.path.exists(p): return
    rows = []
    with gzip.open(p, "rt") as g:
        for line in g:
            r = json.loads(line); ev = r.get("timing_events") or []
            t = ts(ev[0]["timestamp"]) if ev else None
            rows.append([f"tracelab_{r['provider']}", "agent", r["session_id"], r["round_index"], t, r["input_tokens_total"], r.get("prefix_tokens") or 0, r.get("output_tokens") or 0])
    t0 = min(x[4] for x in rows if x[4] is not None)
    f, w = out(os.path.join(dst, "tracelab.csv.gz"))
    for x in rows:
        x[4] = "" if x[4] is None else round(x[4] - t0, 3); w.writerow(x)
    f.close(); print("tracelab", len(rows))

def copilot(src, dst):
    tars = sorted(glob.glob(os.path.join(src, "date.2026-06-*.tar.gz")))
    if not tars: return
    f, w = out(os.path.join(dst, "copilot2026.csv.gz")); n = 0; t0 = None
    for tp in tars:
        with tarfile.open(tp) as tf:
            for m in tf:
                if not m.name.endswith(".jsonl.gz"): continue
                with gzip.open(tf.extractfile(m), "rt") as g:
                    for line in g:
                        s = json.loads(line); idx = 0
                        for turn in s.get("turns", []):
                            for c in turn.get("llm_calls", []):
                                tk = c.get("tokens") or {}
                                if tk.get("prompt") is None or c.get("result") != "Success": continue
                                t = ts(c["timestamp"]); t0 = t if t0 is None else min(t0, t)
                                w.writerow(["copilot2026", "agent", s["session_id"], idx, t, tk["prompt"], tk.get("cached") or 0, tk.get("completion") or 0]); idx += 1; n += 1
        print(tp, n)
    f.close()
    open(os.path.join(dst, "copilot2026.t0"), "w").write(str(t0))  # t_s in this file is absolute epoch seconds; subtract t0

if __name__ == "__main__":
    src, dst = sys.argv[1], sys.argv[2]; os.makedirs(dst, exist_ok=True)
    if os.path.exists(os.path.join(dst, ".done")): print("already reduced"); sys.exit(0)
    for fn in (tracelab, burst, azure, copilot): fn(src, dst)
    open(os.path.join(dst, ".done"), "w").write("ok")
