"""Self-Revision Training data (docs/PLAN.md §4.7 item 4; SD-Zero phase 1):

    L = L_generation + L_revision
    L_generation = − Σ_t log p_θ(y*_t | x, y*_<t)
    L_revision   = − Σ_t log p_θ(y*_t | x, ŷ, f, y*_<t)

x is the task, y* a verified solution, ŷ an earlier answer that failed
verification and f the verifier's feedback inside a fixed revision instruction.
Both terms are plain SFT examples (`rsi.train.data.SFTExample`), so training is
`rsi.train.sft.train_sft` on their union. A record's two examples have the same
target tokens, so the token-mean loss of `train_sft` weights the two terms
equally; a task solved at the first attempt contributes L_generation only.

The revision conversation is the one the teacher ladder sends at level 3
(`rsi.teacher.ladder._level3`): [user: task, assistant: failed answer,
user: revision instruction]. `revision_messages` builds it for both sides;
tests/unit/test_train_srt.py compares it with the ladder's requests. The
ladder's level 4 (`rsi.teacher.search`) can show more than one earlier
(answer, feedback) turn; such conversations are not represented here.

A task answered through tool calls: the record carries the tools its family offers
(`tools`) and, when the verified solution is a function-calling episode, that
episode's model turns and tool results (`solution_turns`). Both examples then declare
the tools, and the episode follows the task (generation) or the revision instruction
(revision), as the family's loop continues either conversation. Every model turn of the
episode is in the loss; the failed answer of a revision example is not (it is shown as
the ladder shows it: the final reply of the failed attempt, without its tool turns).

Record (one JSON object per line):

    {"task_prompt": "...", "solution_answer": "...", "solution_reasoning": "..." | null,
     "failed_answer": "..." | null, "feedback": "..." | ["...", ...] | null,
     "id": "...", "weight": 1.0,                                  # optional
     "tools": [...], "solution_turns": [...]}                     # optional

    python -m rsi.train.srt RECORDS.jsonl EXAMPLES.jsonl --reasoning-effort medium
    python scripts/train_sft.py EXAMPLES.jsonl OUT_DIR
"""
from __future__ import annotations

import argparse
import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from rsi.train import _runtime as rt
from rsi.train.data import SFTExample

# The wording of rsi.teacher.ladder.failure_feedback and of the task families'
# rsi.curriculum.families.base.feedback_text (a test keeps them equal).
REVISION_HEADER = "Your previous answer was checked by an automatic verifier and did not pass.\n"
REVISION_FOOTER = ("\n\nFind the mistake, correct it, and give a complete new answer in exactly the format "
                   "the task asks for.")
DEFAULT_FEEDBACK = "The verifier rejected the answer."
NO_ANSWER = "(no answer)"  # stands in for an empty failed answer, as in the ladder

RECORD_REQUIRED = ("task_prompt", "solution_answer")
RECORD_OPTIONAL = ("solution_reasoning", "failed_answer", "feedback", "id", "weight", "tools", "solution_turns")


def revision_instruction(feedback: str | Sequence[str] | None) -> str:
    """The user turn that asks for a revision: the feedback as a bullet list inside
    the fixed instruction.

    `feedback` is one statement (str), several (a sequence; duplicates are shown
    once) or None (a generic rejection). A string that already is a complete
    instruction — the return value of this function, of
    `rsi.teacher.ladder.failure_feedback` or of a task family's `feedback` — is
    returned unchanged.
    """
    if isinstance(feedback, str):
        if feedback.startswith(REVISION_HEADER) and feedback.endswith(REVISION_FOOTER):
            return feedback
        items = [feedback]
    else:
        items = list(feedback or ())
    if not all(isinstance(it, str) for it in items):
        raise TypeError("feedback must be a string, a sequence of strings or None")
    items = [it.strip() for it in items if it.strip()] or [DEFAULT_FEEDBACK]
    body = "\n".join(f"- {it}" for it in dict.fromkeys(items))
    return REVISION_HEADER + body + REVISION_FOOTER


def revision_messages(task_prompt: str, failed_answer: str | None,
                      feedback: str | Sequence[str] | None) -> list[dict[str, str]]:
    """The conversation that asks the model to revise a failed answer; the same at
    inference (teacher ladder level 3) and in training."""
    return [
        {"role": "user", "content": task_prompt},
        {"role": "assistant", "content": failed_answer or NO_ANSWER},
        {"role": "user", "content": revision_instruction(feedback)},
    ]


def build_srt_examples(records: Iterable[dict[str, Any]], *,
                       reasoning_effort: str | float | None) -> list[dict[str, Any]]:
    """SFT example dicts for self-revision training.

    Per record: a generation example (task -> solution) and, when `failed_answer`
    is not None, a revision example (`revision_messages` -> the same solution).
    Records that share task and solution (several failed answers of one task) give
    one generation example. Example ids are `<record id>:gen` / `<record id>:rev`.
    With `solution_turns` the solution is that episode and its final reply: the
    generation example trains every model turn (`train_turns` "all"), the revision
    example those after the revision instruction ("episode"). `tools` are declared
    in both.
    """
    out: list[dict[str, Any]] = []
    seen_generation: set[tuple[str, str, str | None]] = set()
    for n, rec in enumerate(records):
        if not isinstance(rec, dict):
            raise TypeError(f"record {n}: expected an object")
        unknown = set(rec) - set(RECORD_REQUIRED) - set(RECORD_OPTIONAL)
        if unknown:
            raise ValueError(f"record {n}: unknown fields: {sorted(unknown)}")
        missing = [k for k in RECORD_REQUIRED if not isinstance(rec.get(k), str) or not rec[k]]
        if missing:
            raise ValueError(f"record {n}: missing or empty: {missing}")
        task, failed, feedback = rec["task_prompt"], rec.get("failed_answer"), rec.get("feedback")
        if failed is not None and not isinstance(failed, str):
            raise ValueError(f"record {n}: 'failed_answer' must be a string or null")
        if failed is None and feedback is not None:
            raise ValueError(f"record {n}: 'feedback' without a 'failed_answer'")
        turns = rec.get("solution_turns") or ()
        if not isinstance(turns, (list, tuple)):  # a bad record is a ValueError that names it, as above
            raise ValueError(f"record {n}: 'solution_turns' must be a list of messages")  # noqa: TRY004
        rid = rec.get("id") or f"srt-{n}"
        target = {"answer": rec["solution_answer"], "reasoning": rec.get("solution_reasoning"),
                  "reasoning_effort": reasoning_effort, "weight": rec.get("weight", 1.0), "tools": rec.get("tools")}
        try:
            key = (task, target["answer"], target["reasoning"])
            if key not in seen_generation:
                seen_generation.add(key)
                out.append(SFTExample(messages=({"role": "user", "content": task}, *turns), id=f"{rid}:gen",
                                      train_turns="all" if turns else "last", **target).to_dict())
            if failed is not None:
                out.append(SFTExample(messages=(*revision_messages(task, failed, feedback), *turns),
                                      id=f"{rid}:rev", train_turns="episode" if turns else "last",
                                      **target).to_dict())
        except (ValueError, TypeError) as e:
            raise ValueError(f"record {n}: {e}") from e
    return out


def load_srt_records(path: str | Path) -> list[dict[str, Any]]:
    out = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                out.append(json.loads(line))
            except ValueError as e:
                raise ValueError(f"{path}:{n}: {e}") from e
    return out


def write_srt_examples(records_path: str | Path, examples_path: str | Path, *,
                       reasoning_effort: str | float | None) -> dict[str, Any]:
    """Records JSONL -> SFT examples JSONL. Returns the counts."""
    records = load_srt_records(records_path)
    try:
        examples = build_srt_examples(records, reasoning_effort=reasoning_effort)
    except ValueError as e:
        raise ValueError(f"{records_path}: {e}") from e
    if not examples:
        raise ValueError(f"{records_path}: no records")
    path = Path(examples_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(e, ensure_ascii=False) + "\n" for e in examples)
    n_rev = sum(e["id"].endswith(":rev") for e in examples)
    return {"n_records": len(records), "n_generation": len(examples) - n_rev, "n_revision": n_rev,
            "examples_path": str(path)}


def train_srt(records_path: str | Path, out_dir: str | Path, *,
              reasoning_effort: str | float | None, **sft_kwargs: Any) -> dict[str, Any]:
    """Self-revision training: write `out_dir/srt_examples.jsonl` from the records and
    run `train_sft` on it (`sft_kwargs` are its keyword arguments). Saves
    `out_dir/adapter` + `out_dir/metrics.json`; the metrics are those of `train_sft`
    with kind "srt" and the example counts. Returns the metrics dict."""
    counts = write_srt_examples(records_path, Path(out_dir) / "srt_examples.jsonl",
                                reasoning_effort=reasoning_effort)
    from rsi.train.sft import train_sft

    metrics = train_sft(counts["examples_path"], out_dir, **sft_kwargs)
    metrics = {**metrics, "kind": "srt", "records_path": str(records_path),
               "reasoning_effort": reasoning_effort, **counts}
    rt.write_metrics(out_dir, metrics)
    return metrics


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description="Write the SFT examples of self-revision training (train with scripts/train_sft.py).")
    ap.add_argument("records", help="JSONL of SRT records (see rsi/train/srt.py)")
    ap.add_argument("examples", help="output JSONL of SFT examples")
    ap.add_argument("--reasoning-effort", default="medium",
                    help="effort of the training prompts: a level name or a number in [0, 0.99]")
    a = ap.parse_args(argv)
    try:
        effort: str | float = float(a.reasoning_effort)
    except ValueError:
        effort = a.reasoning_effort
    print(json.dumps(write_srt_examples(a.records, a.examples, reasoning_effort=effort)))


if __name__ == "__main__":
    main()
