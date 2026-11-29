"""Block G: experiments added after the 10-paper gap analysis (research/acceptance-analysis.md, section 7).
G1 batch-size sweep (as in ML.ENERGY, Where-Does-the-Energy-Go, Camel)
G2 sustained 30-min load and thermals (as in the edge sustained-load and HybridInfer papers)
G3 reasoning on/off, energy per correct answer (as in Where-Does-the-Energy-Go and ML.ENERGY reasoning results)
G4 10-repetition precision comparison for formal statistics (as in Laskowski et al., Energies 2026)
Resumable: data/raw/blockG.<part>.done. Run after the main campaign; reuses its helpers."""
import sys, os, json, time, random, gc, re, traceback
sys.path.insert(0, os.path.dirname(__file__))
import campaign as C
from mlx_lm.sample_utils import make_sampler
from campaign import mx, G, load, snapshot_download, window, log, status, ban_eos, last, therm, sys_acc, drop_model, RAW, CORPUS

OUT = f"{RAW}/blockG.jsonl"
def done(part): return os.path.exists(f"{RAW}/blockG.{part}.done")
def mark(part): open(f"{RAW}/blockG.{part}.done", "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
def get(repo):
    C.wait_for_power(); status(f"G download {repo}"); snapshot_download(repo); model, tok = load(repo)
    last(G.stream_generate(model, tok, "Warm up the model.", max_tokens=32)); return model, tok
def free(repo):
    gc.collect(); mx.clear_cache(); drop_model(repo); time.sleep(5)
def idle(f, tag, s=10):
    _, dt, e = window(lambda: time.sleep(s)); log(f, dict(block="G", part=tag, kind="idle", wall_s=dt, energy_mj=e, therm=therm()))

def g1(f):
    for repo in ["mlx-community/Qwen2.5-3B-Instruct-4bit", "mlx-community/Qwen2.5-7B-Instruct-4bit", "mlx-community/Meta-Llama-3.1-8B-Instruct-4bit"]:
        model, tok = get(repo); ids = tok.encode(CORPUS); ban = ban_eos(tok); rng = random.Random(3); idle(f, "G1")
        for rep in range(3):
            bs = [1, 2, 4, 8, 16, 32, 64]; rng.shuffle(bs)
            for b in bs:
                prompts = [ids[s:s + 512] for s in (rng.randint(0, len(ids) - 600) for _ in range(b))]
                try:
                    r, dt, e = window(lambda: G.batch_generate(model, tok, prompts, max_tokens=256, return_token_ids=True,
                                                               logits_processors=[ban], completion_batch_size=b, prefill_batch_size=min(b, 8)))
                    log(f, dict(block="G", part="G1", repo=repo, batch=b, rep=rep, prompt_tokens=512 * b, gen_tokens=sum(len(t) for t in r.token_ids),
                                wall_s=dt, energy_mj=e, therm=therm()))
                except Exception as ex:
                    log(f, dict(block="G", part="G1", repo=repo, batch=b, rep=rep, error=repr(ex)[:300]))
                mx.clear_cache(); time.sleep(2); status(f"G1 {repo} b={b} rep={rep}")
        del model, tok; free(repo)

def g2(f, minutes=30):
    repo = "mlx-community/Qwen2.5-7B-Instruct-4bit"; model, tok = get(repo); ids = tok.encode(CORPUS); ban = ban_eos(tok); rng = random.Random(5)
    _, dt, e = window(lambda: time.sleep(120)); log(f, dict(block="G", part="G2", kind="idle_before", wall_s=dt, energy_mj=e, therm=therm()))
    t_end = time.time() + 60 * minutes; it = 0
    while time.time() < t_end:
        s = rng.randint(0, len(ids) - 600); p = ids[s:s + 512]
        r, dt, e = window(lambda: last(G.stream_generate(model, tok, p, max_tokens=512, logits_processors=[ban])))
        log(f, dict(block="G", part="G2", kind="iter", it=it, wall_s=dt, energy_mj=e, gen_tps=r.generation_tps, prompt_tps=r.prompt_tps, therm=therm()))
        it += 1; status(f"G2 sustained iter {it}")  # no pause: continuous load
    _, dt, e = window(lambda: time.sleep(120)); log(f, dict(block="G", part="G2", kind="idle_after", wall_s=dt, energy_mj=e, therm=therm()))
    del model, tok; free(repo)

def g3(f):
    items = C.qdata()["gsm8k"]
    for repo in ["mlx-community/Qwen3-1.7B-4bit", "mlx-community/Qwen3-4B-4bit", "mlx-community/Qwen3-8B-4bit"]:
        model, tok = get(repo); idle(f, "G3")
        # Qwen3 model-card sampling settings for each mode; fixed seed
        for mode, think, mt, temp, top_p in [("nothink", False, 512, 0.7, 0.8), ("think", True, 4096, 0.6, 0.95)]:
            if os.path.exists(f"{RAW}/blockG3.{repo.split('/')[-1]}.{mode}.jsonl"): continue  # resumable per model and mode
            cbs = 8 if think else 16  # 4096-token thinking at batch 16 ran out of GPU memory (Qwen3-4B, 2026-11-27)
            mx.random.seed(0)
            msgs = [[{"role": "user", "content": f"Solve the problem. Think step by step, then give the final answer as a number after '####'.\n\n{it['q']}"}] for it in items]
            prompts = [tok.apply_chat_template(m, add_generation_prompt=True, enable_thinking=think) for m in msgs]
            try:
                r, dt, e = window(lambda: G.batch_generate(model, tok, prompts, max_tokens=mt, return_token_ids=True, completion_batch_size=cbs,
                                                           sampler=make_sampler(temp=temp, top_p=top_p)))
                outs = []
                for it, tx, tids in zip(items, r.texts, r.token_ids):
                    closed = (not think) or ("</think>" in tx)
                    ans = tx.split("</think>")[-1] if think else tx
                    outs.append(dict(gold=it["a"], ntok=len(tids), closed=closed, correct=bool(closed and C.score("gsm8k", it, ans)), text=tx))
                acc = sum(o["correct"] for o in outs) / len(outs)
                log(f, dict(block="G", part="G3", repo=repo, mode=mode, max_tokens=mt, temp=temp, top_p=top_p, batch=cbs, n=len(items), gen_tokens=sum(o["ntok"] for o in outs),
                            unfinished=sum(not o["closed"] for o in outs), acc=acc, wall_s=dt, energy_mj=e, therm=therm()))
                with open(f"{RAW}/blockG3.{repo.split('/')[-1]}.{mode}.jsonl", "w") as g:
                    for o in outs: g.write(json.dumps(o) + "\n")
            except Exception:
                log(f, dict(block="G", part="G3", repo=repo, mode=mode, error=traceback.format_exc()[-800:]))
            mx.clear_cache(); time.sleep(3); status(f"G3 {repo} {mode}")
        del model, tok; free(repo)

def g4(f, reps=10, repos=None, part="G4", extra=None):
    repos = repos or [f"mlx-community/{m}-{p}" for m in ["Qwen2.5-1.5B-Instruct", "Llama-3.2-3B-Instruct"] for p in ["4bit", "8bit", "bf16"]]
    for repo in repos:
        model, tok = get(repo); ids = tok.encode(CORPUS); ban = ban_eos(tok); rng = random.Random(9); idle(f, part)
        for rep in range(reps):
            tasks = ["combo", "decode"]; rng.shuffle(tasks)
            for kind in tasks:
                s = rng.randint(0, len(ids) - 2400)
                try:
                    if kind == "combo":
                        p = ids[s:s + 2048]; fn = lambda: last(G.stream_generate(model, tok, p, max_tokens=256, logits_processors=[ban]))
                    else:
                        cache = C.make_prompt_cache(model); last(G.stream_generate(model, tok, ids[s:s + 512], max_tokens=1, prompt_cache=cache))
                        fn = lambda: last(G.stream_generate(model, tok, ids[s + 512:s + 513], max_tokens=512, prompt_cache=cache, logits_processors=[ban]))
                    r, dt, e = window(fn)
                    log(f, dict(block="G", part=part, repo=repo, kind=kind, rep=rep, wall_s=dt, energy_mj=e, prompt_tokens=r.prompt_tokens,
                                gen_tokens=r.generation_tokens, gen_tps=r.generation_tps, prompt_tps=r.prompt_tps, peak_mem_gb=r.peak_memory, therm=therm(), **(extra or {})))
                except Exception as ex:
                    log(f, dict(block="G", part=part, repo=repo, kind=kind, rep=rep, error=repr(ex)[:300]))
                mx.clear_cache(); time.sleep(1.5); status(f"{part} {repo} {kind} rep={rep}")
        del model, tok; free(repo)

if __name__ == "__main__":
    parts = sys.argv[1:] or ["G4", "G1", "G2", "G3"]
    with open(OUT, "a") as f:
        for part in parts:
            if done(part): continue
            try:
                {"G1": g1, "G2": g2, "G3": g3, "G4": g4}[part](f); mark(part)
            except Exception:
                log(f, dict(block="G", part=part, error=traceback.format_exc()[-1500:]))
    status("BLOCK_G_DONE")
