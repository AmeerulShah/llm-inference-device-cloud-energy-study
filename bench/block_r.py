"""Block R (2026-12-16): 30-repetition replication of the headline device numbers.
On-device energy studies commonly use 20-30 repetitions with formal statistics (e.g. 30 repetitions + Wilcoxon/Holm in
'Sustainability Is Not Linear', 20 iterations + CV in the edge sustained-load study). This block adds 30 repetitions of the headline points to the main campaign.
Here the four variants behind the headline claims (break-even <= 8 for dense 8B; MoE up to 49/60; gpt-oss at 8; the 7B used for
the phone comparison) are re-measured at the exact headline configuration: decode 256 tokens at context depth 512, chip counters,
same warm-thermal protocol (90 s generation, 10 s idle), 30 repetitions, with an idle window every 10 repetitions.
Resumable: data/raw/blockR.<variant>.done. Models are restored from the local blob store (no download); not deleted afterwards.
"""
import sys, os, time, random, gc
sys.path.insert(0, os.path.dirname(__file__))
import campaign as C
from campaign import mx, G, load, snapshot_download, window, log, status, ban_eos, last, therm, RAW, CORPUS
from mlx_lm.models.cache import make_prompt_cache

REPOS = ["mlx-community/Meta-Llama-3.1-8B-Instruct-4bit", "mlx-community/Qwen2.5-7B-Instruct-4bit",
         "mlx-community/gpt-oss-20b-MXFP4-Q8", "mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit"]
REPS, DEPTH, OUT_TOK, WARM = 30, 512, 256, 90
OUT = f"{RAW}/blockR.jsonl"

def main():
    f = open(OUT, "a")
    for repo in REPOS:
        tag = repo.split("/")[-1]
        if os.path.exists(f"{RAW}/blockR.{tag}.done"):
            continue
        C.wait_for_power(); status(f"R load {tag}")
        snapshot_download(repo); model, tok = load(repo)
        ids = tok.encode(CORPUS); ban = ban_eos(tok); rng = random.Random(11)
        def sl(n):
            s = rng.randint(0, len(ids) - n - 2); return ids[s:s + n]
        t_w = time.time()
        while time.time() - t_w < WARM:
            last(G.stream_generate(model, tok, sl(512), max_tokens=128, logits_processors=[ban]))
        log(f, dict(block="R", repo=repo, kind="warmup", wall_s=time.time() - t_w, power=C.power_info()))
        for rep in range(REPS):
            if rep % 10 == 0:
                _, dt, e = window(lambda: time.sleep(10)); log(f, dict(block="R", repo=repo, kind="idle", rep=rep, wall_s=dt, energy_mj=e, therm=therm()))
            cache = make_prompt_cache(model); p = sl(DEPTH + 1)
            last(G.stream_generate(model, tok, p[:-1], max_tokens=1, prompt_cache=cache))
            r, dt, e = window(lambda: last(G.stream_generate(model, tok, p[-1:], max_tokens=OUT_TOK, prompt_cache=cache, logits_processors=[ban])))
            log(f, dict(block="R", repo=repo, kind="decode", L=DEPTH, O=OUT_TOK, rep=rep, wall_s=dt, energy_mj=e,
                        gen_tokens=r.generation_tokens, gen_tps=r.generation_tps, peak_mem_gb=r.peak_memory, therm=therm(), power=C.power_source()))
            status(f"R {tag} rep={rep}"); mx.clear_cache(); time.sleep(1.5)
        open(f"{RAW}/blockR.{tag}.done", "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
        del model, tok; gc.collect(); mx.clear_cache(); time.sleep(5)
    print("BLOCK_R_DONE")

if __name__ == "__main__":
    main()
