"""Block H: device energy boundary. The chip counters (CPU, GPU, DRAM, Neural Engine) miss fans, storage, the rest of the SoC and power delivery.
The cloud side is reported at server level (GPU x boundary factor), so the device side needs the same: marginal whole-system energy per unit of chip-counter energy.
Protocol: idle 5 min, steady decode 10 min, idle 5 min, steady prefill 10 min, idle 5 min (Qwen2.5-7B-4bit; display state unchanged throughout).
Whole-system load comes from the battery controller (AccumulatedSystemLoad, 1 Hz mW samples published every ~60 s); a snapshot is logged every ~20 s.
marginal factor = (system load W in phase - idle system load W) / (chip-counter W in phase - idle chip-counter W).  Output: data/raw/blockH.jsonl"""
import sys, os, time, random, gc
sys.path.insert(0, os.path.dirname(__file__))
import campaign as C
from campaign import mx, G, load, snapshot_download, window, log, status, ban_eos, last, therm, drop_model, RAW, CORPUS
TAG = os.environ.get("H_TAG", "blockH"); OUT = f"{RAW}/{TAG}.jsonl"; REPO = os.environ.get("H_REPO", "mlx-community/Qwen2.5-7B-Instruct-4bit")
if os.path.exists(f"{RAW}/{TAG}.done"): sys.exit(0)
def idle(f, tag, s):
    t_end = time.time() + s
    while time.time() < t_end:
        _, dt, e = window(lambda: time.sleep(20)); log(f, dict(block="H", phase=tag, kind="idle", wall_s=dt, energy_mj=e))
def load_phase(f, tag, s, fn):
    t_end = time.time() + s
    while time.time() < t_end:
        res, dt, e = window(fn); log(f, dict(block="H", phase=tag, kind="load", wall_s=dt, energy_mj=e, gen_tokens=res.generation_tokens, prompt_tokens=res.prompt_tokens, therm=therm()))
with open(OUT, "a") as f:
    (None if os.environ.get("H_ANY_POWER") else C.wait_for_power()); status("H download"); snapshot_download(REPO); model, tok = load(REPO)
    ids = tok.encode(CORPUS); ban = ban_eos(tok); rng = random.Random(5)
    last(G.stream_generate(model, tok, ids[:512], max_tokens=32)); mx.clear_cache()
    status("H idle1"); idle(f, "idle1", 300)
    status("H decode"); load_phase(f, "decode", 600, lambda: last(G.stream_generate(model, tok, ids[(s := rng.randint(0, len(ids) - 600)):s + 512], max_tokens=512, logits_processors=[ban])))
    status("H idle2"); idle(f, "idle2", 300)
    status("H prefill"); load_phase(f, "prefill", 600, lambda: last(G.stream_generate(model, tok, ids[(s := rng.randint(0, len(ids) - 4200)):s + 4096], max_tokens=1)))
    status("H idle3"); idle(f, "idle3", 300)
    del model, tok; gc.collect(); mx.clear_cache(); drop_model(REPO)
open(f"{RAW}/{TAG}.done", "w").write(time.strftime("%Y-%m-%d %H:%M:%S")); status("BLOCK_H_DONE")
