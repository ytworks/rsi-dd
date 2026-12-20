"""Offline CPU tests for image-conditioned SFT and on-policy distillation.

Set RSI_INKLING_PROCESSOR to a local Inkling-2-Mini processor snapshot for the
additional full-template round-trip. No pretrained weights are downloaded.
"""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("rdkit")
pytest.importorskip("PIL")

from rsi.medchem import train
from rsi.medchem.tasks import MedChemFamily
from rsi.train import _runtime as rt

CFG = {"effort": "medium", "max_seq_len": 8192}


@pytest.fixture
def example():
    # Two drawings, no external assets or source files.
    case = {
        "group": "fixture",
        "unit": "x",
        "endpoint": "synthetic",
        "compounds": [{"smiles": "O", "value": 1}, {"smiles": "C", "value": 2}],
    }
    return train.Example(
        MedChemFamily().make(case, "rationale", 12), '{"difference":1}', "B minus A"
    )


class LocalProcessor:
    """A small byte vocabulary. Each image yields two 40 × 40 RGB tiles."""

    image_token_id = 256

    def __init__(self):
        self.tokenizer = self

    def __len__(self):
        return 257

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return list(text.encode())

    def apply_chat_template(
        self, messages, *, tokenize, add_generation_prompt, reasoning_effort
    ):
        assert not tokenize and add_generation_prompt and reasoning_effort == "medium"
        text, *images = messages[0]["content"]
        assert len(images) == 2 and all(x["type"] == "image" for x in images)
        return text["text"]

    def __call__(self, *, text, images, add_special_tokens, return_tensors):
        assert not add_special_tokens and return_tensors == "pt"
        tiles = []
        for image in images:
            assert image.mode == "RGB"
            data = torch.tensor(
                list(image.resize((80, 40)).tobytes()), dtype=torch.float32
            )
            tiles.extend(data.view(40, 80, 3).chunk(2, dim=1))
        ids = list(text.encode()) + [self.image_token_id] * len(tiles) + [10]
        return SimpleNamespace(
            input_ids=torch.tensor([ids]),
            pixel_values=torch.stack(tiles) / 127.5 - 1,
            image_grid_thw=torch.tensor([[1, 1, 2]] * len(images)),
        )


def test_only_shifted_assistant_positions_are_supervised(example):
    proc = LocalProcessor()
    batch = train.encode(proc, example, CFG)
    ids, labels, cols = batch["ids"][0], batch["labels"], batch["cols"]
    n = len(ids) - len(labels)
    assert cols.tolist() == list(range(n - 1, len(ids) - 1))
    assert torch.equal(ids[cols + 1], labels)
    assert bytes(labels.tolist()).decode() == train.render_target(
        example.answer, example.reasoning
    )
    assert ids[:n].tolist().count(proc.image_token_id) == 4
    assert not torch.equal(*batch["pixel_values"].chunk(2))
    assert train.encode(proc, example, dict(CFG, max_seq_len=len(ids)))["ids"].equal(
        batch["ids"]
    )
    with pytest.raises(train.TooLong):
        train.encode(proc, example, dict(CFG, max_seq_len=len(ids) - 1))
    with pytest.raises(ValueError, match="image content/order"):
        train.encode(
            proc,
            replace(
                example,
                task=example.task.model_copy(
                    update={"image_refs": example.task.image_refs[::-1]}
                ),
            ),
            CFG,
        )
    for invalid in ([], [proc.image_token_id], [-1], [len(proc)], [True]):
        with pytest.raises(ValueError, match="invalid model turn"):
            train.encode(proc, replace(example, sampled_ids=invalid), CFG)


@pytest.mark.parametrize("distill", [False, True])
def test_long_windows_keep_images_context_and_all_labels_once(example, distill):
    proc = LocalProcessor()
    ex = replace(
        example,
        sampled_ids=list(range(10, 210)),
        privileged="PRIVATE" if distill else None,
    )
    a = train.encode(proc, ex, CFG)
    b = train.encode(proc, ex, CFG, teacher=True) if distill else None
    prompt_size = (b or a)["ids"].shape[1] - len(ex.sampled_ids)
    limit = prompt_size + 35
    small = dict(CFG, max_seq_len=limit)
    assert (
        train.encode(proc, ex, small, allow_windows=True)["labels"].tolist()
        == ex.sampled_ids
    )
    windows = list(train.training_windows(a, b, limit))
    assert len(windows) > 2
    cursor = 0
    for student, teacher in windows:
        if distill:
            assert torch.equal(student["labels"], teacher["labels"])
        for part, whole in [(student, a), (teacher, b)]:
            if whole is None:
                assert part is None
                continue
            seq = part["ids"][0]
            n = whole["ids"].shape[1] - len(ex.sampled_ids)
            assert len(seq) <= limit and torch.equal(seq[:n], whole["ids"][0, :n])
            assert torch.equal(seq[part["cols"] + 1], part["labels"])
            assert part["pixel_values"] is whole["pixel_values"]
            assert torch.equal(seq[n : n + 2], a["labels"][:2])
            if cursor:
                assert seq[part["cols"][0]] == a["labels"][cursor - 1]
            assert (
                part["labels"].tolist()
                == ex.sampled_ids[cursor : cursor + len(part["labels"])]
            )
        cursor += len(student["labels"])
    assert cursor == len(ex.sampled_ids)
    assert next(train.training_windows(a, b, 8192))[0] is a
    with pytest.raises(train.TooLong):
        list(train.training_windows(a, b, prompt_size))


def test_teacher_and_student_must_score_the_same_sampled_sequence(example):
    proc = LocalProcessor()
    ex = replace(example, privileged="PRIVATE", sampled_ids=[77, 46, 32, 65])
    student, teacher = [train.encode(proc, ex, CFG, teacher=t) for t in (False, True)]
    assert student["labels"].tolist() == teacher["labels"].tolist() == ex.sampled_ids
    assert teacher["cols"][0] > student["cols"][0]
    assert torch.equal(student["pixel_values"], teacher["pixel_values"])
    for b, expected in ((student, False), (teacher, True)):
        text = bytes(t for t in b["ids"][0].tolist() if t < 256)
        assert (b"PRIVATE" in text) is expected
    teacher["labels"][0] += 1
    with pytest.raises(ValueError, match="same rollout"):
        train.loss(torch.nn.Linear(1, 1), student, teacher)


def _tiny_model(vocab, image_token_id):
    """Actual random Inkling2Loop architecture, with only a rank-2 value adapter trainable."""
    transformers = pytest.importorskip("transformers", minversion="5.25.1")
    cfg = transformers.Inkling2LoopConfig(
        text_config={
            "vocab_size": vocab,
            "unpadded_vocab_size": vocab,
            "hidden_size": 16,
            "num_hidden_layers": 3,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 8,
            "eos_token_id": 0,
            "swa_num_attention_heads": 2,
            "swa_num_key_value_heads": 1,
            "swa_head_dim": 8,
            "d_rel": 4,
            "moe_intermediate_size": 16,
            "n_routed_experts": 2,
            "num_experts_per_tok": 1,
            "n_layers_per_attn_res_block": 1,
            "loop_layer_index_start": 1,
            "loop_layer_index_end": 2,
            "loop_num_passes": 2,
            "loop_gate_rank": 4,
        },
        vision_config={
            "hidden_size": 16,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "text_hidden_size": 16,
            "projection_hidden_dim": 16,
        },
        image_token_id=image_token_id,
    )
    model = (
        transformers.Inkling2LoopForConditionalGeneration(cfg)
        .cpu()
        .requires_grad_(False)
    )
    proj = model.model.language_model.layers[1].self_attn.v_proj
    linear = proj.linear

    class Adapter(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.base = linear
            self.lora_pair = torch.nn.ModuleDict(
                {
                    key: torch.nn.Sequential(
                        torch.nn.Linear(linear.in_features, 2, bias=False),
                        torch.nn.Linear(2, linear.out_features, bias=False),
                    )
                    for key in (rt.STUDENT_ADAPTER, rt.TEACHER_ADAPTER)
                }
            )
            self.active = rt.STUDENT_ADAPTER
            self.lora_pair[rt.TEACHER_ADAPTER].requires_grad_(False)

        def forward(self, x):
            return self.base(x) + self.lora_pair[self.active](x)

    proj.linear = adapter = Adapter()
    model.set_adapter = lambda name: setattr(adapter, "active", name)
    return model, adapter


@pytest.fixture
def cpu():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(302)
            yield
    finally:
        torch.set_num_threads(threads)


@pytest.mark.parametrize("distill", [False, True, "revision"])
def test_image_conditioned_update_on_tiny_inkling(cpu, example, distill):
    proc = LocalProcessor()
    model, adapter = _tiny_model(len(proc), proc.image_token_id)
    student, frozen = (
        adapter.lora_pair[rt.STUDENT_ADAPTER],
        adapter.lora_pair[rt.TEACHER_ADAPTER],
    )
    frozen.load_state_dict(student.state_dict())
    ex = (
        replace(example, privileged="private context", sampled_ids=[101, 5, 99, 37, 52])
        if distill
        else example
    )
    if distill == "revision":
        ex = replace(
            ex, privileged=None, feedback="Review prior answer. Failed checks."
        )
    batch = train.encode(proc, ex, CFG)
    teacher = train.encode(proc, ex, CFG, teacher=True) if distill else None
    before = [p.detach().clone() for p in student.parameters()]
    optimizer = torch.optim.AdamW(student.parameters(), lr=1e-3, weight_decay=0)
    value, tokens, _ = train.loss(model, batch, teacher, top_k=16, chunk=3)
    assert value.isfinite() and value > 0 and tokens == batch["labels"].numel()
    assert adapter.active == rt.STUDENT_ADAPTER
    with torch.no_grad():

        def logits(b):
            return model(
                input_ids=b["ids"],
                pixel_values=b["pixel_values"],
                image_grid_thw=b["image_grid_thw"],
                attention_mask=torch.ones_like(b["ids"]),
                use_cache=False,
            ).logits[0, b["cols"]]

        z = logits(batch)
        assert not torch.equal(
            z,
            logits({**batch, "pixel_values": torch.zeros_like(batch["pixel_values"])}),
        )
        if distill:
            with rt.teacher_mode(model, True):
                ref = train.opsd.kl_topk_tail(z, logits(teacher), 16).sum()
        else:
            ref = torch.nn.functional.cross_entropy(z, batch["labels"], reduction="sum")
        torch.testing.assert_close(value, ref)
    (value / tokens).backward()
    assert all(
        p.grad is not None and p.grad.isfinite().all() and p.grad.abs().sum() > 0
        for p in student.parameters()
    )
    assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
    optimizer.step()
    assert any(
        not p.equal(b) for p, b in zip(student.parameters(), before, strict=True)
    )
    assert all(p.equal(b) for p, b in zip(frozen.parameters(), before, strict=True))


@pytest.mark.skipif(
    not os.environ.get("RSI_INKLING_PROCESSOR"),
    reason="local processor snapshot not configured",
)
def test_local_inkling_template_and_full_image_expansion(cpu, example):
    from transformers import AutoProcessor

    proc = AutoProcessor.from_pretrained(
        os.environ["RSI_INKLING_PROCESSOR"], local_files_only=True
    )
    batch = train.encode(proc, example, CFG)
    content = [
        {"type": "text", "text": example.task.prompt},
        {"type": "image"},
        {"type": "image"},
    ]
    messages = [
        {"role": "user", "content": content},
        {
            "role": "assistant",
            "content": example.answer,
            "reasoning_content": example.reasoning,
        },
    ]
    full = proc.apply_chat_template(
        messages, tokenize=False, reasoning_effort=CFG["effort"]
    )
    grid = batch["image_grid_thw"].prod(-1).tolist()
    assert len(grid) == 2 and min(grid) > 1
    parts = full.split(proc.image_token)
    assert len(parts) == 3
    expanded = (
        parts[0]
        + proc.image_token * grid[0]
        + parts[1]
        + proc.image_token * grid[1]
        + parts[2]
    )
    assert batch["ids"][0].tolist() == proc.tokenizer.encode(
        expanded, add_special_tokens=False
    )
    assert torch.equal(batch["ids"][0, batch["cols"] + 1], batch["labels"])
    model, _ = _tiny_model(len(proc.tokenizer), proc.image_token_id)
    value, _, _ = train.loss(model, batch, chunk=4)
    value.backward()
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters()
    )


@pytest.mark.parametrize("windowed", [False, True])
def test_trainer_commits_and_verifies_the_converted_adapter(
    cpu, tmp_path, monkeypatch, example, windowed
):
    """Use the real optimizer and file conversion with a tiny one-projection PEFT stand-in."""
    from rsi.eval.adapter_check import AdapterSpec

    proc = LocalProcessor()
    model, adapter = _tiny_model(len(proc), proc.image_token_id)
    from safetensors.torch import save_file

    def save(directory, *, selected_adapters):
        assert selected_adapters == [rt.STUDENT_ADAPTER]
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        stem = "base_model.model.model.language_model.layers.0.self_attn.v_proj.linear"
        student = adapter.lora_pair[rt.STUDENT_ADAPTER]
        save_file(
            {
                f"{stem}.lora_A.weight": student[0].weight,
                f"{stem}.lora_B.weight": student[1].weight,
            },
            str(path / "adapter_model.safetensors"),
        )
        train.write(path / "adapter_config.json", {"r": 2, "lora_alpha": 2})

    monkeypatch.setattr(model, "save_pretrained", save)
    monkeypatch.setattr(
        train,
        "AdapterSpec",
        lambda rank: AdapterSpec(rank, layers=1, modules=(("wv_dv", 16, 8),)),
    )
    for name in (
        "synchronize",
        "reset_peak_memory_stats",
        "max_memory_allocated",
        "max_memory_reserved",
    ):
        monkeypatch.setattr(torch.cuda, name, lambda: 0)
    cfg = {**CFG, "rank": 2, "grad_accum": 2, "top_k": 16}
    if windowed:
        cfg["max_seq_len"] = int(train.encode(proc, example, CFG)["cols"][0]) + 44
    trainer = train.Trainer(tmp_path, cfg, hf=None)
    trainer.proc = proc
    monkeypatch.setattr(trainer, "_load", lambda *_: (model, {}))
    examples = [example, replace(example, reasoning=None)]
    key = trainer.train(examples, "M0", 1e-3, 7, lambda: None)
    record = train.read(tmp_path / key / "binding.json")
    assert record["metrics"]["steps"] == 1
    assert record["metrics"]["tokens"] == sum(
        len(train.encode(proc, ex, CFG)["labels"]) for ex in examples
    )
    assert record["examples"] == 2 and record["dropped"] == 0
    assert record["windowed_examples"] == (2 if windowed else 0)
    assert record["trained_topics"] == {"observation": 2}
    assert key == trainer.train(
        examples, "M0", 1e-3, 7, lambda: pytest.fail("cache miss")
    )

    def exhausted():
        raise TimeoutError

    cfg["grad_accum"] = 1
    with pytest.raises(TimeoutError):
        trainer.train(examples, "M0", 1e-3, 7, exhausted)
    (tmp_path / key / "vllm" / "adapter_model.safetensors").write_bytes(b"changed")
    with pytest.raises(ValueError, match="hash"):
        trainer.adapter(key)


def test_revision_prior_is_private_and_has_no_gold_answer(example):
    proc = LocalProcessor()
    ex = replace(
        example, feedback="PREVIOUS RESPONSE AND BINARY CHECK", sampled_ids=[5, 7, 10]
    )
    a, b = (train.encode(proc, ex, CFG, teacher=t) for t in (False, True))
    assert torch.equal(a["labels"], b["labels"])
    for batch, teacher in ((a, False), (b, True)):
        text = bytes(t for t in batch["ids"][0].tolist() if t < 256)
        assert (b"PREVIOUS RESPONSE" in text) == teacher
        assert b"Verified reference" not in text
    with pytest.raises(ValueError, match="ambiguous"):
        train.encode(proc, replace(ex, privileged="unwanted"), CFG, teacher=True)
