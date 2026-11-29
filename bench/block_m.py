"""Block M: a mixture-of-experts model on the device (added in the 2026-11-28 gap audit).
Why: a MoE model reads only its active experts per token at batch 1 (~3B of 30B parameters), so on the device it may give 30B-class quality at
small-model decode energy, while in the cloud the same model costs more per token than a dense 8B (ML.ENERGY: Qwen3-30B-A3B-Instruct-2507 vs Llama 3.1 8B).
Same model as ML.ENERGY's cloud measurement: Qwen3-30B-A3B-Instruct-2507 (device: MLX 4-bit, 17.2 GB; cloud: bf16).
Runs the campaign's blocks A (contexts up to 8,192 tokens: memory limit 19.07 GB) and E (quality, batch 8), plus one model-load measurement.
Output: data/raw/Qwen3-30B-A3B-Instruct-2507-4bit.jsonl (+ quality files), same format as the campaign."""
import sys, os, time, gc, traceback
sys.path.insert(0, os.path.dirname(__file__))
import campaign as C
from campaign import mx, load, snapshot_download, window, log, status, therm, power_source, drop_model, RAW, CORPUS, last, G
C.BATCH = 8; C.PREFILL_L = [128, 512, 2048, 8192]; C.DECODE_D = [512, 8192]
v = dict(id="Qwen3-30B-A3B-Instruct-2507-4bit", repo="mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit", family="qwen3moe", params_b=30.5, active_b=3.3, prec="4bit", max_ctx=8192)
if os.path.exists(f"{RAW}/{v['id']}.done"): sys.exit(0)
Q = C.qdata(); pinfo = C.wait_for_power()
with open(f"{RAW}/{v['id']}.jsonl", "a") as f:
    try:
        status(f"M {v['id']} download"); snapshot_download(v["repo"])
        _, dt, e = window(lambda: time.sleep(10)); log(f, dict(block="idle", wall_s=dt, energy_mj=e, power=power_source(), therm=therm(), variant=v, **pinfo))
        (model, tok), dt, e = window(lambda: load(v["repo"])); log(f, dict(block="D", rep=0, wall_s=dt, energy_mj=e))
        ids = tok.encode(CORPUS)
        C.run_block_A(model, tok, ids, v, f)
        C.run_block_E(model, tok, v, f, Q)
        del model, tok; gc.collect(); mx.clear_cache()
        open(f"{RAW}/{v['id']}.done", "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
    except Exception:
        log(f, dict(block="fatal", error=traceback.format_exc()[-1500:]))
drop_model(v["repo"]); status("BLOCK_M_DONE")
