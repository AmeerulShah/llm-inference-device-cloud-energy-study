"""Block F: live validation. Replays sampled real requests (token counts from the traces, text from a fixed corpus) on the Mac
with the variant each policy chose (analysis/policy.py with EXPORT_F=1 writes data/derived/f_requests.csv), and measures energy and time.
Checks (1) predicted vs measured energy per request and (2) measured savings of the energy-aware policy vs the baselines.
A cached prefix is prefilled outside the measured window (as a warm prompt cache would be). Output tokens are capped at O_CAP.
Resumable: skips (req_id, variant) pairs already in data/raw/blockF.jsonl."""
import sys, os, json, time, random, gc
sys.path.insert(0, os.path.dirname(__file__))
import pandas as pd
import campaign as C
from campaign import mx, G, load, snapshot_download, window, log, status, ban_eos, last, therm, drop_model, RAW, PROJ, CORPUS
O_CAP = 2048
OUT = f"{RAW}/blockF.jsonl"
req = pd.read_csv(f"{PROJ}/data/derived/f_requests.csv")
loc = req[req.choice != "cloud"].drop_duplicates(["req_id", "choice"])
done = set()
if os.path.exists(OUT):
    for l in open(OUT):
        r = json.loads(l)
        if "req_id" in r and "error" not in r: done.add((r["req_id"], r["variant"]))
with open(OUT, "a") as f:
    for v, g in loc.groupby("choice"):
        todo = [r for r in g.itertuples() if (r.req_id, v) not in done]
        if not todo: continue
        C.wait_for_power(); repo = f"mlx-community/{v}"; status(f"F download {v}"); snapshot_download(repo); model, tok = load(repo)
        ids = tok.encode(CORPUS); ban = ban_eos(tok); rng = random.Random(13)
        last(G.stream_generate(model, tok, ids[:512], max_tokens=32))
        _, dt, e = window(lambda: time.sleep(10)); log(f, dict(block="F", kind="idle", variant=v, wall_s=dt, energy_mj=e, therm=therm()))
        rng.shuffle(todo)
        for r in todo:
            O = min(int(r.O), O_CAP); s = rng.randint(0, len(ids) - r.L - 2); p = ids[s:s + int(r.L)]
            try:
                if r.cached > 0:
                    cache = C.make_prompt_cache(model); last(G.stream_generate(model, tok, p[:int(r.cached)], max_tokens=1, prompt_cache=cache))
                    fn = lambda: last(G.stream_generate(model, tok, p[int(r.cached):], max_tokens=O, prompt_cache=cache, logits_processors=[ban]))
                else:
                    fn = lambda: last(G.stream_generate(model, tok, p, max_tokens=O, logits_processors=[ban]))
                res, dt, e = window(fn)
                log(f, dict(block="F", req_id=int(r.req_id), trace=r.trace, task=r.task, variant=v, L=int(r.L), O=O, O_trace=int(r.O), cached=int(r.cached),
                            wall_s=dt, energy_mj=e, gen_tokens=res.generation_tokens, prompt_tps=res.prompt_tps, gen_tps=res.generation_tps, therm=therm()))
            except Exception as ex:
                log(f, dict(block="F", req_id=int(r.req_id), variant=v, error=repr(ex)[:300]))
            mx.clear_cache(); time.sleep(1); status(f"F {v} req {r.req_id}")
        del model, tok; gc.collect(); mx.clear_cache(); drop_model(repo); time.sleep(5)
status("BLOCK_F_DONE")
