"""Score HumanEval generations by running each problem's unit tests in a subprocess with a timeout.
Run in an isolated sandbox (the cloud workspace), never on the Mac."""
import json, sys, glob, re, os, subprocess, tempfile
import pandas as pd
RAW, OUT = sys.argv[1], sys.argv[2]
probs = {r.task_id: r for r in pd.read_parquet(sys.argv[3]).itertuples()}
def code_of(text, prompt):
    m = re.findall(r"```(?:python)?\n(.*?)```", text, re.S)
    body = m[0] if m else text
    return body if "def " in body else prompt + body
rows = []; items = []
for fn in sorted(glob.glob(f"{RAW}/*.humaneval.jsonl")):
    variant = os.path.basename(fn).replace(".humaneval.jsonl", ""); ok = 0; n = 0
    for l in open(fn):
        g = json.loads(l); p = probs[g["id"]]; n += 1
        src = code_of(g["text"], p.prompt)
        prog = src + "\n\n" + p.test + f"\n\ncheck({p.entry_point})\n"
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as t: t.write(prog); path = t.name
        try:
            r = subprocess.run([sys.executable, "-I", path], capture_output=True, timeout=10); passed = r.returncode == 0; ok += passed
        except subprocess.TimeoutExpired: passed = False
        finally: os.unlink(path)
        items.append(dict(variant=variant, task_id=g["id"], passed=bool(passed)))
    rows.append(dict(variant=variant, n=n, pass_at_1=ok / n))
pd.DataFrame(rows).to_csv(OUT, index=False); pd.DataFrame(items).to_csv(OUT.replace("scores", "items"), index=False); print(pd.DataFrame(rows))
