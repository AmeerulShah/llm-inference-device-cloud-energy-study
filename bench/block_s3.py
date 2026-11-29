"""Block S3: precision parity, Llama 3.1 8B bf16 on the Mac (cloud ML.ENERGY is bf16), energy only for the device-vs-cloud comparison (added 2026-11-28 06:45 PT).
Qwen3-8B dense, MLX 4-bit on the Mac vs ML.ENERGY's measured cloud curve for Qwen3-8B (H100/B200, bf16). Energy only (block A, all contexts):
the same weights on both sides, so quality is matched by construction up to quantization (G3 already measured Qwen3-8B-4bit quality).
Output: data/raw/Qwen3-8B-4bit.jsonl (campaign format)."""
import sys, os, time, gc, traceback
sys.path.insert(0, os.path.dirname(__file__))
import campaign as C
from campaign import mx, load, snapshot_download, window, log, status, therm, power_source, drop_model, RAW, CORPUS
v = dict(id="Meta-Llama-3.1-8B-Instruct-bf16", repo="mlx-community/Meta-Llama-3.1-8B-Instruct-bf16", family="llama3", params_b=8, prec="bf16", max_ctx=8192)  # 16 GB: contexts <= 8,192 (GPU working-set limit 19.07 GB)
if os.path.exists(f"{RAW}/{v['id']}.done"): sys.exit(0)
pinfo = C.wait_for_power()
with open(f"{RAW}/{v['id']}.jsonl", "a") as f:
    try:
        status(f"S {v['id']} download"); snapshot_download(v["repo"])
        _, dt, e = window(lambda: time.sleep(10)); log(f, dict(block="idle", wall_s=dt, energy_mj=e, power=power_source(), therm=therm(), variant=v, **pinfo))
        (model, tok), dt, e = window(lambda: load(v["repo"])); log(f, dict(block="D", rep=0, wall_s=dt, energy_mj=e))
        C.run_block_A(model, tok, tok.encode(C.CORPUS), v, f)
        del model, tok; gc.collect(); mx.clear_cache()
        open(f"{RAW}/{v['id']}.done", "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
    except Exception:
        log(f, dict(block="fatal", error=traceback.format_exc()[-1500:]))
drop_model(v["repo"]); status("BLOCK_S_DONE")
