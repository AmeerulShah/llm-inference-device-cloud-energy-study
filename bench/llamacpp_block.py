"""Block B: second runtime (llama.cpp, Metal GPU; plus CPU-only for one model).
Each test is its own llama-bench invocation inside an energy window; a load-only invocation is measured and subtracted."""
import json, os, subprocess, time, sys
from zeus_apple_silicon import AppleEnergyMonitor
from huggingface_hub import hf_hub_download
PROJ = os.environ["PROJ"]; OUT = f"{PROJ}/data/raw/llamacpp_blockB.jsonl"
GGUF = [("Qwen/Qwen2.5-0.5B-Instruct-GGUF", "qwen2.5-0.5b-instruct-q4_k_m.gguf"), ("Qwen/Qwen2.5-0.5B-Instruct-GGUF", "qwen2.5-0.5b-instruct-q8_0.gguf"),
        ("Qwen/Qwen2.5-3B-Instruct-GGUF", "qwen2.5-3b-instruct-q4_k_m.gguf"), ("Qwen/Qwen2.5-3B-Instruct-GGUF", "qwen2.5-3b-instruct-q8_0.gguf"),
        ("bartowski/Llama-3.2-3B-Instruct-GGUF", "Llama-3.2-3B-Instruct-Q4_K_M.gguf"), ("bartowski/Llama-3.2-3B-Instruct-GGUF", "Llama-3.2-3B-Instruct-Q8_0.gguf")]
mon = AppleEnergyMonitor()
def bench(path, p, n, r, ngl):
    cmd = ["llama-bench", "-m", path, "-p", str(p), "-n", str(n), "-r", str(r), "-ngl", str(ngl), "-o", "json"]
    mon.begin_window("b"); t0 = time.perf_counter(); res = subprocess.run(cmd, capture_output=True, text=True); dt = time.perf_counter() - t0; m = mon.end_window("b")
    try: js = json.loads(res.stdout)
    except Exception: js = None
    return dict(wall_s=dt, energy_mj=dict(cpu=m.cpu_total_mj, gpu=m.gpu_mj, dram=m.dram_mj, ane=m.ane_mj), bench=js, rc=res.returncode, err=res.stderr[-300:] if res.returncode else "")
with open(OUT, "a") as f:
    for repo, fn in GGUF:
        path = hf_hub_download(repo, fn)
        for ngl in ([99, 0] if fn == "qwen2.5-3b-instruct-q4_k_m.gguf" else [99]):
            tests = [("load_only", 1, 0, 1)] + [("prefill", L, 0, 3) for L in (512, 2048, 8192)] + [("decode", 0, 128, 3)]
            for kind, p, n, r in tests:
                rec = bench(path, p, n, r, ngl); rec.update(repo=repo, file=fn, ngl=ngl, kind=kind, p=p, n=n, reps=r, t=time.time())
                f.write(json.dumps(rec) + "\n"); f.flush(); time.sleep(3)
        os.remove(path) if os.path.exists(path) else None
print("BLOCK_B_DONE")
