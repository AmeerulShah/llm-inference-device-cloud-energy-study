"""Measurement campaign: on-device LLM inference energy on Apple Silicon (MLX).
Blocks per model variant: D (load), A (prefill / decode / combined), C (prompt cache, 4-bit only), E (quality, 4-bit and 8-bit).
Resumable: a variant with data/raw/<id>.done is skipped. Everything stays inside the project folder (see env.sh)."""
import json, os, sys, time, random, subprocess, glob, gc, traceback, statistics, importlib, re, shutil
import numpy as np
import mlx.core as mx
from mlx_lm import load
G = importlib.import_module("mlx_lm.generate")
from mlx_lm.models.cache import make_prompt_cache
from zeus_apple_silicon import AppleEnergyMonitor
from huggingface_hub import snapshot_download, hf_hub_download
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    import soc_temp
except Exception:
    soc_temp = None

PROJ = os.environ["PROJ"]; RAW = f"{PROJ}/data/raw"; os.makedirs(RAW, exist_ok=True)
STATUS = f"{PROJ}/data/status.txt"
REPS, PREFILL_L, DECODE_D, DECODE_O = 3, [128, 512, 2048, 8192, 32768], [512, 8192, 32768], 256
COMBOS = [(512, 128), (2048, 512), (8192, 128)]
CACHE_P, CACHE_A, CACHE_O = [8192, 24576], [256, 1024], 128
WARMUP_S = 90
MIN_WINDOW_S = 2.0  # short operations are repeated inside one window until it lasts >= 2 s
QSETS = {"gsm8k": 200, "mmlu": 200, "humaneval": 164}
BATCH = 16

def V(repo, fam, b, prec, max_ctx=32768):
    vid = repo.split("/")[-1]
    return dict(id=vid, repo=repo, family=fam, params_b=b, prec=prec, max_ctx=max_ctx)
VARIANTS = []
for prec in ["4bit", "8bit", "bf16"]:
    for s, b in [("0.5B", 0.5), ("1.5B", 1.5), ("3B", 3), ("7B", 7), ("14B", 14)]:
        if prec == "bf16" and b > 4: continue
        VARIANTS.append(V(f"mlx-community/Qwen2.5-{s}-Instruct-{prec}", "qwen2.5", b, prec, 8192 if (b == 14 and prec == "8bit") else 32768))
    for s, b in [("1B", 1), ("3B", 3)]:
        VARIANTS.append(V(f"mlx-community/Llama-3.2-{s}-Instruct-{prec}", "llama3", b, prec))
    if prec != "bf16": VARIANTS.append(V(f"mlx-community/Meta-Llama-3.1-8B-Instruct-{prec}", "llama3", 8, prec))
    for s, b in [("1b", 1), ("4b", 4)]:
        VARIANTS.append(V(f"mlx-community/gemma-3-{s}-it-{prec}", "gemma3", b, prec))
    if prec != "bf16":
        VARIANTS.append(V(f"mlx-community/Phi-4-mini-instruct-{prec}", "phi4", 3.8, prec))
        VARIANTS.append(V(f"mlx-community/Mistral-7B-Instruct-v0.3-{prec}", "mistral", 7, prec))

mon = AppleEnergyMonitor()
_wid = [0]
def window(fn):
    # unique key per window, and always closed: an exception inside fn (e.g. GPU out-of-memory) once left key "w" open,
    # which made every later window fail ("Measurement with specified key already exists") on 2026-11-27
    _wid[0] += 1; key = f"w{_wid[0]}"
    mon.begin_window(key); t0 = time.perf_counter()
    try:
        res = fn()
    except BaseException:
        try: mon.end_window(key)
        except Exception: pass
        raise
    dt = time.perf_counter() - t0; m = mon.end_window(key)
    e = dict(cpu=m.cpu_total_mj, gpu=m.gpu_mj, dram=m.dram_mj, ane=m.ane_mj, pcl=m.performance_cluster_mj, ecl=m.efficiency_cluster_mj)
    return res, dt, e
def therm():
    out = subprocess.run(["pmset", "-g", "therm"], capture_output=True, text=True).stdout
    return {k: int(v) for k, v in re.findall(r"(\w+_Limit)\s*=\s*(\d+)", out)}
def power_source():
    return "AC" if "AC Power" in subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout else "battery"
def sys_acc():
    """Whole-system power telemetry from the battery controller (works on AC, no sudo).
    AccumulatedSystemPowerIn is a running sum of mW samples; SystemPowerInAccumulatorCount counts the samples."""
    try:
        out = subprocess.run(["ioreg", "-rw0", "-c", "AppleSmartBattery"], capture_output=True, text=True, timeout=5).stdout
        keys = ("AccumulatedSystemPowerIn", "SystemPowerInAccumulatorCount", "SystemPowerIn", "AccumulatedSystemLoad", "SystemLoadAccumulatorCount", "UpdateTime")
        return {k: int(m.group(1)) for k in keys if (m := re.search(r'"%s" ?= ?(\d+)' % k, out))}
    except Exception:
        return {}
MIN_ADAPTER_W = 60  # a 30 W adapter drained the battery and power-limited the chip on 2026-11-27 (data/conditions.txt)
def power_info():
    out = subprocess.run(["ioreg", "-rw0", "-c", "AppleSmartBattery"], capture_output=True, text=True, timeout=5).stdout
    w = re.search(r'"AdapterDetails" = \{[^}]*?"Watts"=(\d+)', out); c = re.search(r'"CurrentCapacity" = (\d+)', out)
    ext = re.search(r'"ExternalConnected" = (Yes|No)', out)
    return dict(adapter_w=int(w.group(1)) if w else 0, battery_pct=int(c.group(1)) if c else None, ac=bool(ext and ext.group(1) == "Yes"))
BATT_START, BATT_RESUME = 60, 95  # on a weak adapter the battery covers the gap: start a variant only with >= 60%; if lower, recharge to 95%
_charging = {"on": False}
def wait_for_power():
    """Full-power condition: a >= 60 W adapter, or a weaker adapter while the battery still covers the deficit (it ran clean down to ~10% on 2026-11-27)."""
    while True:
        pi = power_info()
        if pi["ac"] and pi["adapter_w"] >= MIN_ADAPTER_W and (pi["battery_pct"] or 0) >= 30: _charging["on"] = False; return pi  # 60 W can still dip the battery at peak load
        b = pi["battery_pct"] or 0
        if pi["ac"] and not _charging["on"] and b >= BATT_START: return pi
        if pi["ac"] and _charging["on"] and b >= BATT_RESUME: _charging["on"] = False; return pi
        _charging["on"] = True
        status(f"WAITING_FOR_POWER adapter={pi['adapter_w']}W battery={b}% (recharging to {BATT_RESUME}%; a >= {MIN_ADAPTER_W} W adapter avoids pauses)"); time.sleep(60)
def status(msg):
    open(STATUS, "w").write(time.strftime("%Y-%m-%d %H:%M:%S ") + msg + "\n")
def log(f, rec):
    rec["t"] = time.time(); rec["sys"] = sys_acc()
    try: rec["temp"] = soc_temp.summary() if soc_temp else None
    except Exception: rec["temp"] = None
    f.write(json.dumps(rec) + "\n"); f.flush()

def corpus_text():
    lib = sorted(glob.glob(os.path.join(os.path.dirname(os.__file__), "*.py")))
    return "\n".join(open(p, errors="ignore").read() for p in lib)[:1_500_000]
CORPUS = corpus_text()

def ban_eos(tok):
    eos = list(getattr(tok, "eos_token_ids", None) or [tok.eos_token_id]); state = {}
    def proc(tokens, logits):
        if "b" not in state:
            b = np.zeros(logits.shape[-1], dtype=np.float32); b[[i for i in eos if i < logits.shape[-1]]] = -1e9; state["b"] = mx.array(b)
        return logits + state["b"]
    return proc

def last(gen):
    r = None
    for r in gen: pass
    return r

def run_block_A(model, tok, ids, v, f):
    ban = ban_eos(tok); rng = random.Random(7)
    def sl(n): s = rng.randint(0, len(ids) - n - 2); return ids[s:s + n]
    def prefill(L):
        p = sl(L); return lambda: last(G.stream_generate(model, tok, p, max_tokens=1, logits_processors=[ban]))
    def decode(D):
        cache = make_prompt_cache(model); p = sl(D + 1)
        last(G.stream_generate(model, tok, p[:-1], max_tokens=1, prompt_cache=cache))
        return lambda: last(G.stream_generate(model, tok, p[-1:], max_tokens=DECODE_O, prompt_cache=cache, logits_processors=[ban]))
    def combo(L, O):
        p = sl(L); return lambda: last(G.stream_generate(model, tok, p, max_tokens=O, logits_processors=[ban]))
    tasks = [("prefill", L, 1) for L in PREFILL_L if L <= v["max_ctx"]] + [("decode", D, DECODE_O) for D in DECODE_D if D <= v["max_ctx"]] + [("combo", L, O) for L, O in COMBOS]
    # warm-up: 90 s of continuous generation so every variant starts from the same warm thermal state
    t_w = time.time()
    while time.time() - t_w < WARMUP_S: last(G.stream_generate(model, tok, sl(512), max_tokens=128, logits_processors=[ban]))
    log(f, dict(block="warmup", wall_s=time.time() - t_w))
    _, dt, e = window(lambda: time.sleep(10)); log(f, dict(block="idle_warm", wall_s=dt, energy_mj=e, therm=therm()))
    energies = {}; short_n = {}
    def one(kind, L, O, rep):
        try:
            fn = prefill(L) if kind == "prefill" else decode(L) if kind == "decode" else combo(L, O)
            n = 1
            if kind != "decode" and (kind, L, O) in short_n:
                n = short_n[(kind, L, O)]; base = fn; fn = lambda: [base() for _ in range(n)][-1]
            r, dt, e = window(fn)
            if n == 1 and kind != "decode" and dt < MIN_WINDOW_S and (kind, L, O) not in short_n:
                short_n[(kind, L, O)] = int(MIN_WINDOW_S / max(dt, 0.01)) + 1  # applied from the next rep; this rep is logged as a calibration run
                log(f, dict(block="A", kind=kind, L=L, O=O, rep=rep, calibration=True, wall_s=dt, energy_mj=e)); mx.clear_cache(); time.sleep(1.5)
                return one(kind, L, O, rep)
            e = {k: (v / n if not isinstance(v, list) else [x / n for x in v]) for k, v in e.items()}; dt = dt / n
            log(f, dict(block="A", kind=kind, L=L, O=O, rep=rep, n_inner=n, wall_s=dt, energy_mj=e, prompt_tokens=r.prompt_tokens, gen_tokens=r.generation_tokens,
                        prompt_tps=r.prompt_tps, gen_tps=r.generation_tps, peak_mem_gb=r.peak_memory, therm=therm()))
            energies.setdefault((kind, L, O), []).append(sum(e[k] for k in ("cpu", "gpu", "dram", "ane")))
        except Exception as ex:
            log(f, dict(block="A", kind=kind, L=L, O=O, rep=rep, error=repr(ex)[:300]))
        mx.clear_cache(); time.sleep(1.5)
    for rep in range(REPS):
        order = tasks[:]; rng.shuffle(order)
        for kind, L, O in order:
            status(f"{v['id']} A {kind} L={L} rep={rep}"); one(kind, L, O, rep)
    for (kind, L, O), es in list(energies.items()):  # extra rep if spread > 5%
        if len(es) >= 2 and statistics.pstdev(es) / statistics.mean(es) > 0.05: one(kind, L, O, REPS)

def run_block_C(model, tok, ids, v, f):
    rng = random.Random(11); ban = ban_eos(tok)
    for P in CACHE_P:
        if P + 1024 + CACHE_O > v["max_ctx"] + 1024: continue
        for A in CACHE_A:
            for rep in range(REPS):
                s = rng.randint(0, len(ids) - P - A - 2); pre, app = ids[s:s + P], ids[s + P:s + P + A]
                try:
                    cache = make_prompt_cache(model); last(G.stream_generate(model, tok, pre, max_tokens=1, prompt_cache=cache))
                    r, dt, e = window(lambda: last(G.stream_generate(model, tok, app, max_tokens=CACHE_O, prompt_cache=cache, logits_processors=[ban])))
                    log(f, dict(block="C", mode="cached", P=P, A=A, rep=rep, wall_s=dt, energy_mj=e, gen_tokens=r.generation_tokens))
                    del cache; mx.clear_cache(); time.sleep(1.5)
                    r, dt, e = window(lambda: last(G.stream_generate(model, tok, pre + app, max_tokens=CACHE_O, logits_processors=[ban])))
                    log(f, dict(block="C", mode="uncached", P=P, A=A, rep=rep, wall_s=dt, energy_mj=e, gen_tokens=r.generation_tokens))
                except Exception as ex:
                    log(f, dict(block="C", P=P, A=A, rep=rep, error=repr(ex)[:300]))
                mx.clear_cache(); time.sleep(1.5); status(f"{v['id']} C P={P} A={A} rep={rep}")

def qdata():
    import pandas as pd
    out = {}
    gs = pd.read_parquet(hf_hub_download("openai/gsm8k", "main/test-00000-of-00001.parquet", repo_type="dataset")).head(QSETS["gsm8k"])
    out["gsm8k"] = [dict(q=r.question, a=r.answer.split("####")[-1].strip().replace(",", "")) for r in gs.itertuples()]
    mm = pd.read_parquet(hf_hub_download("cais/mmlu", "all/test-00000-of-00001.parquet", repo_type="dataset")).sample(n=QSETS["mmlu"], random_state=7)
    out["mmlu"] = [dict(q=r.question, choices=list(r.choices), a="ABCD"[int(r.answer)], subject=r.subject) for r in mm.itertuples()]
    he = pd.read_parquet(hf_hub_download("openai/openai_humaneval", "openai_humaneval/test-00000-of-00001.parquet", repo_type="dataset"))
    out["humaneval"] = [dict(task_id=r.task_id, prompt=r.prompt, test=r.test, entry=r.entry_point) for r in he.itertuples()]
    return out

def build(tok, ds, item):
    if ds == "gsm8k":
        msg = f"Solve the problem. Think step by step, then give the final answer as a number after '####'.\n\n{item['q']}"; mt = 512  # v2: 320 truncated 22-37% of answers
    elif ds == "mmlu":
        opts = "\n".join(f"{c}. {o}" for c, o in zip("ABCD", item["choices"]))
        msg = f"Answer the multiple-choice question with only the letter (A, B, C or D).\n\n{item['q']}\n{opts}\nAnswer:"; mt = 32  # v3: 8 tokens cut off verbose models (e.g. "The correct answer is ...")
    else:
        msg = f"Complete the following Python function. Return only the complete function in a ```python code block.\n\n```python\n{item['prompt']}```"; mt = 384
    return tok.apply_chat_template([{"role": "user", "content": msg}], add_generation_prompt=True), mt

def score(ds, item, text):
    if ds == "gsm8k":
        m = re.findall(r"####\s*\**\$?\s*(-?[\d,]*\.?\d+)", text) or re.findall(r"\\boxed\{\s*\$?(-?[\d,]*\.?\d+)", text) or re.findall(r"(-?[\d,]*\.?\d+)", text)
        try: return bool(m) and abs(float(m[-1].replace(",", "")) - float(item["a"])) < 1e-6
        except ValueError: return False
    if ds == "mmlu":
        t = text.strip()
        m = (re.search(r"answer is[:\s]*\**\(?([ABCD])\b", t, re.I) or re.match(r"\**\(?([ABCD])[\.\):\s*]|\**\(?([ABCD])\**$", t)
             or re.search(r"\b([ABCD])[\.\)]", t) or re.search(r"\b([ABCD])\b", t))
        g = next((x for x in (m.groups() if m else ()) if x), None); return g == item["a"]
    return None  # HumanEval scored later in a sandbox

def run_block_E(model, tok, v, f, Q):
    bs = 8 if (v["params_b"] >= 14 and v["prec"] != "4bit") else BATCH  # 14B 8-bit ran out of GPU memory at batch 16
    for ds, items in Q.items():
        built = [build(tok, ds, it) for it in items]; mt = built[0][1]; prompts = [b[0] for b in built]
        texts, ntoks = [], []
        def run():
            for i in range(0, len(prompts), bs):
                r = G.batch_generate(model, tok, prompts[i:i + bs], max_tokens=mt, return_token_ids=True)
                texts.extend(r.texts); ntoks.extend(len(t) for t in r.token_ids)
        try:
            _, dt, e = window(run)
            sc = [score(ds, it, tx) for it, tx in zip(items, texts)]
            acc = None if ds == "humaneval" else sum(sc) / len(sc)
            log(f, dict(block="E", ds=ds, n=len(items), wall_s=dt, energy_mj=e, acc=acc, e_version=2, gen_tokens=sum(ntoks), max_tokens=mt, batch=bs))
            with open(f"{RAW}/{v['id']}.{ds}.jsonl", "w") as g:
                for it, tx, s, nt in zip(items, texts, sc, ntoks): g.write(json.dumps(dict(id=it.get("task_id"), gold=it.get("a"), text=tx, correct=s, ntok=nt)) + "\n")
            open(f"{RAW}/{v['id']}.E2", "a").close()
            if ds == "mmlu": open(f"{RAW}/{v['id']}.M3", "a").close()
        except Exception as ex:
            log(f, dict(block="E", ds=ds, error=repr(ex)[:300]))
        mx.clear_cache(); time.sleep(3); status(f"{v['id']} E {ds}")

def drop_model(repo):
    d = os.path.join(os.environ["HF_HOME"], "hub", "models--" + repo.replace("/", "--"))
    shutil.rmtree(d, ignore_errors=True)

def rerun_E(v, Q):
    """v2 quality block for variants finished before the GSM8K budget fix (320 -> 512 tokens)."""
    with open(f"{RAW}/{v['id']}.jsonl", "a") as f:
        try:
            wait_for_power(); status(f"{v['id']} E2 download"); snapshot_download(v["repo"]); model, tok = load(v["repo"])
            last(G.stream_generate(model, tok, "Hello", max_tokens=16)); run_block_E(model, tok, v, f, Q)
            del model, tok; gc.collect(); mx.clear_cache()
        except Exception:
            log(f, dict(block="fatal", error=traceback.format_exc()[-1500:]))
    drop_model(v["repo"]); time.sleep(5)

def main(selected):
    Q = qdata()
    for v in VARIANTS:
        if selected and v["id"] not in selected and v["prec"] not in selected: continue
        if os.path.exists(f"{RAW}/{v['id']}.done"): continue
        pinfo = wait_for_power()
        with open(f"{RAW}/{v['id']}.jsonl", "a") as f:
            try:
                status(f"{v['id']} download"); snapshot_download(v["repo"])
                _, dt, e = window(lambda: time.sleep(10)); log(f, dict(block="idle", wall_s=dt, energy_mj=e, power=power_source(), therm=therm(), variant=v, **pinfo))
                loads = []
                for rep in range(3):
                    (model, tok), dt, e = window(lambda: load(v["repo"])); log(f, dict(block="D", rep=rep, wall_s=dt, energy_mj=e))
                    if rep < 2: del model, tok; gc.collect(); mx.clear_cache(); time.sleep(2)
                ids = tok.encode(CORPUS)
                run_block_A(model, tok, ids, v, f)
                if v["prec"] == "4bit": run_block_C(model, tok, ids, v, f)
                if v["prec"] in ("4bit", "8bit"): run_block_E(model, tok, v, f, Q)
                del model, tok; gc.collect(); mx.clear_cache()
                open(f"{RAW}/{v['id']}.done", "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
            except Exception as ex:
                log(f, dict(block="fatal", error=traceback.format_exc()[-1500:]))
        drop_model(v["repo"]); time.sleep(5)
    for v in VARIANTS:  # quality datasets missing for finished variants (e.g. after an out-of-memory error)
        if selected and v["id"] not in selected and v["prec"] not in selected: continue
        if v["prec"] in ("4bit", "8bit") and os.path.exists(f"{RAW}/{v['id']}.done"):
            miss = {ds: Q[ds] for ds in ("gsm8k", "humaneval") if not os.path.exists(f"{RAW}/{v['id']}.{ds}.jsonl")}
            if miss: rerun_E(v, miss)
    for v in VARIANTS:  # MMLU v3 (32-token budget) for variants finished before that fix
        if selected and v["id"] not in selected and v["prec"] not in selected: continue
        if v["prec"] in ("4bit", "8bit") and os.path.exists(f"{RAW}/{v['id']}.done") and not os.path.exists(f"{RAW}/{v['id']}.M3"):
            rerun_E(v, {"mmlu": Q["mmlu"]})
    for v in VARIANTS:  # second pass: quality v2 for early variants
        if selected and v["id"] not in selected and v["prec"] not in selected: continue
        if v["prec"] in ("4bit", "8bit") and os.path.exists(f"{RAW}/{v['id']}.done") and not os.path.exists(f"{RAW}/{v['id']}.E2"): rerun_E(v, Q)
    status("CAMPAIGN_DONE")

if __name__ == "__main__":
    main(sys.argv[1:])
