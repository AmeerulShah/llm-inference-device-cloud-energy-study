"""Measure application-layer bytes per output token for LLM responses served
over an OpenAI-compatible HTTP API, streamed (SSE) and non-streamed.

Usage: python wire_bytes.py --base http://127.0.0.1:8099 --label llama.cpp --out data/derived/wire_bytes_llamacpp.csv
Stdlib only. Counts bytes exactly as received by the client socket above TCP:
status line + headers + body (chunked framing included).
"""
import argparse, csv, http.client, json, socket, statistics, time, urllib.parse

PROMPTS = [
    "Explain in two sentences why the sky is blue.",
    "Write a Python function that returns the n-th Fibonacci number iteratively.",
    "Summarize the causes of the 2008 financial crisis in one paragraph.",
    "What is the difference between TCP and UDP?",
    "Give me three tips for writing a clear email.",
    "Translate to French: The meeting is moved to Thursday afternoon.",
    "Write a SQL query that returns the top five customers by total order value.",
    "Explain what a hash map is to a new programmer.",
    "List the planets of the solar system in order from the sun.",
    "Write a haiku about autumn rain.",
    "How does public-key cryptography work, briefly?",
    "Write a bash one-liner that counts lines in all .py files in a folder.",
    "What are the main symptoms of dehydration?",
    "Describe the water cycle for a ten-year-old.",
    "Refactor this into a list comprehension: out=[]\nfor x in xs:\n  if x>0:\n    out.append(x*x)",
    "What is gradient descent?",
    "Write a short product description for a reusable water bottle.",
    "Explain the CAP theorem in distributed systems.",
    "Give a regular expression that matches a US ZIP code.",
    "What does HTTP status code 429 mean and how should a client handle it?",
    "Write a JavaScript function that debounces another function.",
    "Compare renting and buying a home in three bullet points.",
    "Explain big-O notation with an example.",
    "Write a polite reply declining a meeting invitation.",
    "What is the role of mitochondria in a cell?",
    "Write a unit test in pytest for a function add(a, b).",
    "Explain how a CDN reduces web latency.",
    "Give a one-paragraph history of the printing press.",
    "Write a Go function that reverses a string.",
    "What is the difference between a process and a thread?",
]


def post(host, port, path, payload):
    body = json.dumps(payload).encode()
    req_head = (f"POST {path} HTTP/1.1\r\nHost: {host}:{port}\r\nContent-Type: application/json\r\n"
                f"Content-Length: {len(body)}\r\nAccept: */*\r\nConnection: close\r\n\r\n").encode()
    s = socket.create_connection((host, port), timeout=300)
    s.sendall(req_head + body)
    raw = bytearray()
    recv_calls = 0
    while True:
        b = s.recv(65536)
        if not b:
            break
        raw += b
        recv_calls += 1
    s.close()
    return len(req_head) + len(body), bytes(raw), recv_calls


def dechunk(raw):
    head, _, rest = raw.partition(b"\r\n\r\n")
    if b"transfer-encoding: chunked" not in head.lower():
        return head, rest
    out = bytearray()
    while rest:
        line, _, rest = rest.partition(b"\r\n")
        n = int(line.split(b";")[0] or b"0", 16)
        if n == 0:
            break
        out += rest[:n]
        rest = rest[n + 2:]
    return head, bytes(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--model", default="local")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    u = urllib.parse.urlparse(a.base)
    rows = []
    for i, p in enumerate(PROMPTS):
        for stream in (True, False):
            payload = {"model": a.model, "messages": [{"role": "user", "content": p}],
                       "max_tokens": a.max_tokens, "temperature": 0, "stream": stream}
            if stream:
                payload["stream_options"] = {"include_usage": True}
            up, raw, calls = post(u.hostname, u.port, "/v1/chat/completions", payload)
            head, body = dechunk(raw)
            toks, events, content_events, text = None, 0, 0, ""
            if stream:
                for line in body.split(b"\n"):
                    if not line.startswith(b"data:"):
                        continue
                    events += 1
                    d = line[5:].strip()
                    if d == b"[DONE]":
                        continue
                    j = json.loads(d)
                    if j.get("usage"):
                        toks = j["usage"].get("completion_tokens")
                    for ch in j.get("choices", []):
                        c = (ch.get("delta") or {}).get("content")
                        if c:
                            content_events += 1
                            text += c
            else:
                j = json.loads(body)
                toks = j.get("usage", {}).get("completion_tokens")
                text = j["choices"][0]["message"]["content"]
            if not toks:
                toks = content_events
            rows.append(dict(runtime=a.label, prompt=i, stream=int(stream), out_tokens=toks,
                             text_bytes=len(text.encode()), up_bytes=up, down_bytes=len(raw),
                             header_bytes=len(head) + 4, body_bytes=len(body), sse_events=events,
                             content_events=content_events, recv_calls=calls))
            print(rows[-1], flush=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for s in (1, 0):
        r = [x for x in rows if x["stream"] == s]
        T = sum(x["out_tokens"] for x in r)
        print(f"{a.label} stream={s}: tokens={T} down_B/tok={sum(x['down_bytes'] for x in r)/T:.1f} "
              f"text_B/tok={sum(x['text_bytes'] for x in r)/T:.2f} up_B/req={statistics.mean(x['up_bytes'] for x in r):.0f} "
              f"events/tok={sum(x['sse_events'] for x in r)/T:.3f}")


if __name__ == "__main__":
    main()
