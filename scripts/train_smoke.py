"""GPU smoke test helpers for rsi.train (not part of `make test`).

    gen-sft OUT_DIR                   50 SFT examples of a made-up mapping + held-out queries
    serve-check --url ... OUT.json    ask held-out queries to the adapter and to the base model
    gen-rollouts --url ... OUT.jsonl  sample student rollouts from the base model for OPSD
    gen-bench OUT_DIR --seq-len 2048  fixed-length SFT/OPSD inputs for VRAM / step-time measurement
                                      (needs the tokenizer: run in the training image)

The mapping is invented here, so the base model cannot know it.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rsi.train.data import Rollout, SFTExample, write_jsonl

REGISTRY = {  # station -> code, both invented
    "Tarnwick Hollow": "KT-5829", "Ossby Reach": "MV-3071", "Quillfen Gate": "RD-9164",
    "Brannoch Sidings": "LX-2408", "Yarrowmere": "PZ-7753", "Dunsleet Cross": "HB-6390",
    "Ivel Marrow": "CW-1487", "Skerrowby": "NF-8215", "Pellastone Wharf": "GJ-4936",
    "Hathmoor Lea": "TS-0652",
}
TRAIN_PHRASINGS = [
    "What is the Vellmark registry code for {name}?",
    "Give me the Vellmark registry code of {name}.",
    "In the Vellmark registry, which code is assigned to {name}?",
    "{name}: what's its Vellmark registry code?",
    "Could you tell me the code that the Vellmark registry lists for {name}?",
]
HELDOUT_PHRASINGS = [
    "I'm filing paperwork for {name} with the Vellmark registry. Which code do I put down?",
    "Vellmark registry lookup, please: {name}. Reply with just the code.",
]
LEDGER = {  # second invented mapping, used only for the OPSD rollouts
    "Maren Voss": "4417", "Teodor Halvik": "9082", "Sunniva Brask": "3156", "Okke Draal": "7740",
    "Liesel Quant": "2291", "Bram Ostrander": "6603", "Ylva Kestrel": "1578", "Ansel Rook": "8834",
    "Petra Lindqvist": "5025", "Corwin Aldane": "3969", "Hedda Marsh": "7112", "Jorun Fell": "0486",
}
EFFORT = "low"


def gen_sft(a):
    out = Path(a.out_dir)
    examples = []
    for name, code in REGISTRY.items():
        for i, p in enumerate(TRAIN_PHRASINGS):
            examples.append(SFTExample(
                id=f"{code}-{i}", messages=({"role": "user", "content": p.format(name=name)},),
                reasoning=f"The user wants the Vellmark registry code for {name}. "
                          f"In the Vellmark registry, {name} is listed as {code}.",
                answer=f"The Vellmark registry code for {name} is {code}.",
                reasoning_effort=EFFORT))
    write_jsonl(out / "sft_train.jsonl", examples)
    heldout = [{"name": n, "code": c, "question": p.format(name=n)}
               for n, c in REGISTRY.items() for p in HELDOUT_PHRASINGS]
    (out / "heldout.json").write_text(json.dumps(heldout, indent=1))
    print(f"{len(examples)} training examples, {len(heldout)} held-out queries -> {out}")


def chat(url: str, model: str, messages: list, **kw) -> dict:
    body = {"model": model, "messages": messages, "reasoning_effort": EFFORT, **kw}
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)


def serve_check(a):
    heldout = json.loads(Path(a.heldout).read_text())
    res = {"url": a.url, "reasoning_effort": EFFORT, "models": {}}
    for label, model in (("adapter", a.adapter_model), ("base", a.base_model)):
        rows = []
        for h in heldout:
            r = chat(a.url, model, [{"role": "user", "content": h["question"]}],
                     temperature=0, max_tokens=300, seed=0)
            msg = r["choices"][0]["message"]
            content = msg.get("content") or ""
            rows.append({**h, "content": content,
                         "reasoning": msg.get("reasoning") or msg.get("reasoning_content") or "",
                         "prompt_tokens": r["usage"]["prompt_tokens"],
                         "completion_tokens": r["usage"]["completion_tokens"],
                         "correct": h["code"] in content})
        res["models"][label] = {"model": model, "n": len(rows),
                                "n_correct": sum(x["correct"] for x in rows), "rows": rows}
        print(f"{label} ({model}): {res['models'][label]['n_correct']}/{len(rows)} correct")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False))


def gen_rollouts(a):
    rollouts = []
    for i, (name, number) in enumerate(LEDGER.items()):
        q = f"What is the Orrin ledger number of {name}? Answer in one sentence."
        r = chat(a.url, a.model, [{"role": "user", "content": q}],
                 temperature=1.0, max_tokens=a.max_tokens, seed=1000 + i)
        ch = r["choices"][0]
        msg = ch["message"]
        rollouts.append(Rollout(
            id=f"ledger-{i}", messages=({"role": "user", "content": q},),
            teacher_messages=({"role": "user", "content":
                               f"Verified reference: the Orrin ledger number of {name} is {number}.\n\n{q}"},),
            answer=msg.get("content") or "",
            reasoning=msg.get("reasoning") or msg.get("reasoning_content") or None,
            complete=ch["finish_reason"] == "stop", reasoning_effort=EFFORT))
        print(f"{name}: finish={ch['finish_reason']} tokens={r['usage']['completion_tokens']} "
              f"answer={rollouts[-1].answer[:80]!r}")
    write_jsonl(a.out, rollouts)


def gen_bench(a):
    from transformers import AutoTokenizer

    tk = AutoTokenizer.from_pretrained(a.tokenizer)
    rng = random.Random(0)

    def text(n_tokens: int) -> str:
        """Varied arithmetic lines cut to exactly `n_tokens` tokens."""
        lines = []
        while len(tk(" ".join(lines), add_special_tokens=False)["input_ids"]) < n_tokens + 8:
            x, y = rng.randrange(100, 999), rng.randrange(100, 999)
            lines.append(f"{x} + {y} = {x + y}; {x} * {y} = {x * y}.")
        ids = tk(" ".join(lines), add_special_tokens=False)["input_ids"][:n_tokens]
        return tk.decode(ids)

    out = Path(a.out_dir)
    n_prompt = a.seq_len // 4
    sft = [SFTExample(id=f"bench-{i}", messages=({"role": "user", "content": text(n_prompt)},),
                      answer=text(a.seq_len - n_prompt - 30), reasoning_effort=EFFORT) for i in range(4)]
    write_jsonl(out / f"sft_bench_{a.seq_len}.jsonl", sft)
    # student input ~ seq_len; the teacher additionally reads a privileged context
    ro = []
    for i in range(4):
        q, y = text(n_prompt), text(a.seq_len - n_prompt - 30)
        ro.append(Rollout(id=f"bench-{i}", messages=({"role": "user", "content": q},),
                          teacher_messages=({"role": "user", "content": text(a.context_len) + "\n\n" + q},),
                          answer=y, reasoning_effort=EFFORT))
    write_jsonl(out / f"opsd_bench_{a.seq_len}.jsonl", ro)
    print(f"wrote bench files for seq_len={a.seq_len} to {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("gen-sft")
    p.add_argument("out_dir")
    p.set_defaults(fn=gen_sft)
    p = sub.add_parser("serve-check")
    p.add_argument("--url", default="http://localhost:8027")
    p.add_argument("--adapter-model", default="cand")
    p.add_argument("--base-model", default="thinkingmachines/Inkling-2-Mini")
    p.add_argument("--heldout", required=True)
    p.add_argument("out")
    p.set_defaults(fn=serve_check)
    p = sub.add_parser("gen-rollouts")
    p.add_argument("--url", default="http://localhost:8027")
    p.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    p.add_argument("--max-tokens", type=int, default=400)
    p.add_argument("out")
    p.set_defaults(fn=gen_rollouts)
    p = sub.add_parser("gen-bench")
    p.add_argument("out_dir")
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--context-len", type=int, default=512)
    p.add_argument("--tokenizer", default="thinkingmachines/Inkling-2-Mini")
    p.set_defaults(fn=gen_bench)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
