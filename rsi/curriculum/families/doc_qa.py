"""Questions answered from versioned documents, with citation (knowledge type; dev instruction 1/2, step 3).

The profile's training documents (``materials(profile, manifest, role="train")``, kind ``document``)
are the only material. Per call the family fixes a skill of the profile's taxonomy, one document
(serving that skill), a window of it, the distractor documents shown next to it (more with
difficulty) and whether an unanswerable variant is also made. The same local model writes one
question as a JSON object

    {"question": "...", "answer": "5営業日", "evidence": "<a verbatim quote>", "derivation": null}

and the family decides by machine whether the answer is determined:

- the quote must occur verbatim (up to whitespace / width / case) in the shown window of that
  document version, exactly once (``ambiguous:evidence_not_unique`` otherwise);
- the answer must be contained in the quote after normalisation, or follow from it by
  ``derivation``, an arithmetic expression over numbers that all occur in the quote
  (``ambiguous:answer_not_in_evidence`` otherwise);
- the answer must not be an abstention word, nor appear in the question;
- the reference answer must pass the profile's scorer (``doc_grounded``) itself.

Unanswerable variant (open book only): the sentences holding the evidence are removed from the shown
window; if neither the normalised answer nor the evidence passage (also without its list number: an
ordinal answer such as 「5番目」 never occurs literally) occurs any more in anything shown - another
document may repeat the passage - a second task is made whose reference is an abstention
(``answerable: false``, labelled ``variant: evidence_removed``); otherwise the variant is skipped and
counted (``variant_skipped:value_survives_redaction``). The model never decides that a question is
unanswerable.

``context``: ``open_book`` (default) shows the document windows in the task prompt; ``closed_book``
shows only the catalogue (source ids and versions) and makes no unanswerable variants: the solver
must know the documents.

Skills with fixed treatment (family parameters, operator code): ``abstain_skills`` (default ``abstain``)
get only the evidence-removed variant (``ambiguous:value_survives_redaction`` when it cannot be made);
``version_skills`` (default ``version_diff``) also show another revision of the same document, and the
question must name its version (``ambiguous:version_not_named``) and have an answer the other revision
does not give (``ambiguous:value_in_other_revision``). A quote that also occurs in another shown
document, verbatim or in another spelling (``near_copy``: a notice-board copy with full-width digits and
「下さい」), is ``ambiguous:evidence_in_other_document``.

A citation names the document id (``meta.doc_id``, the same for every revision; the material id is
accepted as an alias) and the version (``meta.version``, e.g. the revision). The answer format is the
profile's ``io.answer_contract`` when it has one (the scorer reads JSON, labelled lines and
``回答: … | 出典: <id> 第<版>版 | 根拠: 「…」``); otherwise one JSON object ``answer`` / ``source_id`` /
``version`` / ``evidence`` (``{"answer": "保留"}`` to abstain). Scoring is
``rsi.domain.scorers.DocGroundedScorer``.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any, ClassVar

from rsi.curriculum.families.base import (
    Built,
    Candidate,
    ProposalContext,
    Reject,
    difficulty_word,
    json_objects,
    scale,
)
from rsi.curriculum.families.domain_common import (
    VALIDATED,
    CallPlan,
    DomainFamily,
    MaterialView,
    ProfileView,
    window,
)
from rsi.domain import scorers
from rsi.domain.scorers import (
    DocGroundedScorer,
    abstain_tokens,
    find_spans,
    is_abstention,
    normalize_value,
    normalized_length,
)
from rsi.store.schemas import Task, Verdict, content_hash, derive_seed
from rsi.verify import toolsim

KIND = "doc_qa"
TYPE = "domain.doc_qa"
VERSION = "1.0.0"

MIN_QUESTION_CHARS = 6
MAX_QUESTION_CHARS = 600
MAX_ANSWER_CHARS = 120
MAX_EVIDENCE_CHARS = 400
MIN_EVIDENCE_CHARS = 4

_LANGUAGE_NAMES = {"ja": "Japanese", "en": "English", "zh": "Chinese", "ko": "Korean"}


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


_ORDINAL_ANSWER = re.compile(r"^(?:手順|ステップ|step)?(\d+)(?:番目|つ目|段階目|番|st|nd|rd|th)?$")
_STEP_MARKER = re.compile(r"^\s*(?:手順|ステップ|step)?\s*(\d+)\s*[.．、,)）:：]")


def ordinal_of_step(answer: str, quote: str, language: str) -> bool:
    """True when the answer names a step by its number ("4番目", "4", "step 4") and the quoted evidence is
    that step of a numbered list (it starts with the same number and a list marker: "4. ...", "４．...")."""
    a = _ORDINAL_ANSWER.match(normalize_value(answer, language).replace(" ", ""))
    q = _STEP_MARKER.match(unicodedata.normalize("NFKC", quote))
    return bool(a and q and int(a.group(1)) == int(q.group(1)))


NEAR_COPY_RATIO = 0.85  # sentence similarity (difflib ratio after dedup.normalize) that counts as the same passage
_SENTENCE_END = re.compile(r"[\n。．!?！？]")


def near_copy(passage: str, text: str) -> bool:
    """Whether `text` holds `passage` or a copy of it in another spelling (下さい / ください, full-width
    digits, punctuation, list numbers): the passage normalised like the benchmark index does
    (`dedup.normalize`) occurs in the normalised text, or some sentence or pair of consecutive sentences of
    `text` matches it at a ratio of at least `NEAR_COPY_RATIO`."""
    from difflib import SequenceMatcher

    from rsi.eval.benchmarks import dedup

    def norm(t: str) -> str:
        return dedup.normalize(_STEP_MARKER.sub("", unicodedata.normalize("NFKC", t), count=1))

    core = norm(passage)
    if len(core) < MIN_EVIDENCE_CHARS:
        return False
    if core in dedup.normalize(text):
        return True
    parts = [norm(x) for x in _SENTENCE_END.split(unicodedata.normalize("NFKC", text))]
    parts = [x for x in parts if x]
    spans = parts + [a + b for a, b in zip(parts, parts[1:])]
    return any(abs(len(x) - len(core)) <= len(core) // 2
               and SequenceMatcher(None, core, x, autojunk=False).ratio() >= NEAR_COPY_RATIO for x in spans)


def _version_key(version: str) -> tuple:
    """Numeric versions in numeric order, others after them in text order."""
    try:
        return (0, float(version), version)
    except ValueError:
        return (1, 0.0, version)


# --- proposals --------------------------------------------------------------------------

@dataclass(frozen=True)
class ParsedQuestion:
    question: str
    answer: str
    evidence: str
    derivation: str | None


_ALIASES = {
    "question": ("question", "質問", "問題"),
    "answer": ("answer", "回答", "答え"),
    "evidence": ("evidence", "根拠", "引用", "quote"),
    "derivation": ("derivation", "計算", "calculation"),
}


def _field(obj: Mapping[str, Any], name: str) -> Any:
    low = {str(k).strip().casefold(): v for k, v in obj.items()}
    return next((low[a.casefold()] for a in _ALIASES[name] if a.casefold() in low), None)


def parse_proposal(text: str) -> ParsedQuestion | str:
    """Parse a proposal (the last JSON object with a question and an answer), or say why it cannot be used."""
    objs = [o for o in json_objects(text) if _field(o, "question") is not None and _field(o, "answer") is not None]
    if not objs:
        return "no_json"
    obj = objs[-1]
    q, a, ev, der = (_field(obj, k) for k in ("question", "answer", "evidence", "derivation"))
    if not isinstance(q, str) or not q.strip():
        return "no_question"
    if isinstance(a, (int, float)) and not isinstance(a, bool):
        a = str(a)
    if not isinstance(a, str) or not a.strip():
        return "no_answer"
    if not isinstance(ev, str) or not ev.strip():
        return "no_evidence"
    if der is not None and not isinstance(der, (str, int, float)):
        return "bad_derivation"
    der = str(der).strip() if der not in (None, "", "null") else None
    return ParsedQuestion(" ".join(q.split()), a.strip(), ev.strip(), der)


def check_derivation(expr: str, evidence: str, answer: str, language: str) -> bool:
    """True if ``expr`` is arithmetic over numbers that all occur in ``evidence`` and its value is the
    leading number of ``answer``."""
    if len(expr) > 100 or not re.fullmatch(r"[\d\s+\-*/().]+", expr):
        return False
    nums = re.findall(r"\d+(?:\.\d+)?", expr)
    have = set(re.findall(r"\d+(?:\.\d+)?", normalize_value(evidence, language)))
    if not nums or any(n not in have for n in nums):
        return False
    try:
        value = toolsim.calc_eval(expr)
    except toolsim.CalcError:
        return False
    m = re.match(r"^([-+]?\d+(?:\.\d+)?)", normalize_value(answer, language))
    if not m:
        return False
    try:
        return abs(Decimal(str(value)) - Decimal(m.group(1))) < Decimal("1e-9")
    except InvalidOperation:
        return False


def sentence_bounds(text: str) -> list[tuple[int, int]]:
    """``[start, end)`` of every sentence (ends at 。．！？!? or a newline, or a period before a space)."""
    out, start = [], 0
    for i, c in enumerate(text):
        if c in "。．！？!?\n" or (c == "." and (i + 1 == len(text) or text[i + 1].isspace())):
            out.append((start, i + 1))
            start = i + 1
    if start < len(text):
        out.append((start, len(text)))
    return out


def redact(text: str, start: int, end: int) -> str:
    """``text`` without the sentences that overlap ``[start, end)``."""
    return "".join(text[s:e] for s, e in sentence_bounds(text) if min(e, end) - max(s, start) <= 0)


# --- prompts -----------------------------------------------------------------------------------

_JA_ANSWER = (
    "回答の形式: 最後の行に次の形の JSON を1つだけ書いてください。\n"
    '{{"answer": "<答えの値だけ>", "source_id": "<出典ID>", "version": "<版>", '
    '"evidence": "<答えの根拠となる箇所を資料から一字一句そのまま引用>"}}\n'
    '資料から答えが確定できない場合は {{"answer": "{abstain}"}} とだけ書いてください。'
)
_EN_ANSWER = (
    "Answer format: end with exactly one JSON object on the last line:\n"
    '{{"answer": "<the value only>", "source_id": "<source id>", "version": "<version>", '
    '"evidence": "<the passage that supports the answer, copied verbatim from the document>"}}\n'
    'If the documents do not determine the answer, write only {{"answer": "{abstain}"}}.'
)


def task_prompt(pv: ProfileView, question: str, docs: Sequence[tuple[str, str, str | None]], context: str,
                abstain: str) -> str:
    """The prompt a solver sees. ``docs``: (source id, version, text or None for the catalogue only)."""
    ja = pv.language == "ja"
    parts: list[str] = []
    if context == "open_book":
        parts.append("次の資料だけを根拠に質問に答えてください。資料に書かれていないことを推測で補ってはいけません。"
                     if ja else "Answer the question from the documents below only. Do not fill in anything the "
                                "documents do not say.")
        for i, (sid, ver, text) in enumerate(docs, 1):
            parts.append((f"【資料{i}】出典ID: {sid}／版: {ver}\n" if ja else f"[Document {i}] source id: {sid} / "
                                                                         f"version: {ver}\n") + (text or "").strip())
    else:
        parts.append("社内資料の内容に基づいて質問に答えてください。" if ja else
                     "Answer the question from what the documents of this domain say.")
        parts.append(("参照できる資料: " if ja else "Documents: ") +
                     "; ".join(f"{sid} ({'版' if ja else 'version'} {ver})" for sid, ver, _ in docs))
    parts.append(("質問: " if ja else "Question: ") + question)
    if pv.answer_contract.strip():          # the profile's own answer format (the scorer reads labelled parts too)
        parts.append(("回答の形式: " if ja else "Answer format: ") + pv.answer_contract.strip())
    else:
        parts.append((_JA_ANSWER if ja else _EN_ANSWER).format(abstain=abstain))
    return "\n\n".join(parts)


def proposal_prompt(pv: ProfileView, plan: CallPlan, text: str, *, difficulty: float, capability_hint: str,
                    examples: Sequence[Any], revisions: Sequence[tuple[MaterialView, str]] = ()) -> str:
    target = plan.materials[0]
    skill = pv.skill(plan.skill)
    lang = _LANGUAGE_NAMES.get(pv.language, pv.language)
    parts = [
        f"You are writing practice questions for a specialised assistant: {pv.title}.",
        f"\nPurpose: {pv.purpose}" if pv.purpose else "",
        f"\nOut of scope (never ask about this): {'; '.join(pv.out_of_scope)}" if pv.out_of_scope else "",
        (f"\n\nWrite an ordinary question that this document answers, with its answer and evidence. It trains "
         f"the skill `{skill.id}` ({skill.description}): the evidence is removed from the document before the "
         "question is asked, so the solver must see that what is left no longer answers it."
         if plan.variant == "unanswerable_only" else
         f"\n\nThe question must exercise the skill `{skill.id}`: {skill.description}"),
        (f"\nTarget difficulty: {difficulty:.2f} on a scale from 0 to 1 ({difficulty_word(difficulty)}): easy "
         "questions ask for a value stated in one sentence; harder ones need conditions or exceptions of the "
         "passage to be combined, or a simple calculation from numbers in it."),
        f"\nWrite the question and the answer in {lang}.",
        f"\n\nDocument (source id: {target.doc_id}, version: {target.version}):\n<<<\n{text}\n>>>",
        "".join(f"\n\nAnother revision of the same document (source id: {m.doc_id}, version: {m.version}), shown "
                f"for contrast:\n<<<\n{t}\n>>>\nThe question must name the version it asks about, and its answer "
                "must be one this other revision does not give." for m, t in revisions),
        ("\n\nRules:\n"
         "- The question must be answerable from this document alone, have exactly one correct answer, and must "
         "not contain the answer.\n"
         '- "answer": only the value (a number with its unit, a date, a name, a short phrase), as the document '
         "writes it.\n"
         '- "evidence": one or two consecutive sentences copied EXACTLY, character for character, from the '
         "document; they must contain the answer.\n"
         '- "derivation": null; or, when the answer is computed from numbers in the evidence, an arithmetic '
         'expression using only those numbers (for example "10+5"), and the answer starts with its result.\n'
         "- The question must differ in idea from the questions that already exist."),
    ]
    if capability_hint.strip():
        parts.append(f"\n\nWhat is known about the solver: {capability_hint.strip()}")
    shown = [e for e in examples if isinstance(e, dict) and e.get("question")]
    if shown:
        parts.append("\n\nQuestions that already exist (do not repeat them):")
        parts += [f"\n- {e['question'][:300]}" for e in shown]
    parts.append('\n\nReply with one JSON object only:\n'
                 '{"question": "...", "answer": "...", "evidence": "...", "derivation": null}')
    return "".join(parts)


# --- the family -------------------------------------------------------------------------------------

class DocQaFamily(DomainFamily):
    name = "doc_qa"
    domain = "doc_qa"                 # Task.domain is the profile id; this names the family's default
    kinds = (KIND,)
    scorer = "doc_grounded"
    material_kinds = ("document",)
    flag_text: ClassVar[Mapping[str, str]] = scorers.FLAG_TEXT
    prefix_text: ClassVar[Mapping[str, str]] = scorers.PREFIX_TEXT

    def __init__(self, *, context: str = "open_book", unanswerable_rate: float = 0.25, max_doc_chars: int = 4_000,
                 max_distractor_chars: int = 1_500, max_distractors: int = 3, max_stored_chars: int = 60_000,
                 abstain_skills: Sequence[str] = ("abstain",), version_skills: Sequence[str] = ("version_diff",)):
        if context not in ("open_book", "closed_book"):
            raise ValueError(f"context must be open_book or closed_book, not {context!r}")
        self.context = context
        self.abstain_skills = tuple(abstain_skills)     # skills trained only by evidence-removed variants
        self.version_skills = tuple(version_skills)     # skills shown another revision of the same document
        self.unanswerable_rate = unanswerable_rate
        self.max_doc_chars = max_doc_chars
        self.max_distractor_chars = max_distractor_chars
        self.max_distractors = max_distractors
        self.max_stored_chars = max_stored_chars

    def usable(self, m: MaterialView) -> bool:
        return m.kind in self.material_kinds and isinstance(m.text, str) and bool(m.text.strip())

    def serves(self, m: MaterialView, skill: str) -> bool:
        """An abstention skill is trained by evidence-removed variants, which any document gives (open
        book), whatever skills the document is tagged with."""
        return (skill in self.abstain_skills and self.context == "open_book") or m.serves(skill)

    # -- planning ---------------------------------------------------------------------
    def plan_call(self, index: int, call_seed: int, skill: str, difficulty: float,
                  candidates: list[MaterialView]) -> CallPlan | str:
        rng = random.Random(derive_seed(call_seed, "plan"))
        if skill in self.abstain_skills and self.context != "open_book":
            return "abstention_needs_open_book"
        if skill in self.version_skills:
            gk = self.pv.group_key
            with_rev = [m for m in candidates if any(gk(o) == gk(m) and o.version != m.version for o in self._materials)]
            if not with_rev:
                return "no_other_revision"
            candidates = with_rev
        target = rng.choice(candidates)
        gk = self.pv.group_key(target)
        revisions = [m for m in self._materials if self.pv.group_key(m) == gk and m.version != target.version] \
            if skill in self.version_skills else []
        revisions = rng.sample(revisions, min(1, len(revisions)))
        others = [m for m in self._materials if self.pv.group_key(m) != gk]
        k = min(len(others), scale(difficulty, 0, self.max_distractors))
        distractors = rng.sample(others, k)
        windows = {target.id: window(target.text or "", self.max_doc_chars, call_seed)}
        for m in [*revisions, *distractors]:
            windows[m.id] = window(m.text or "", self.max_distractor_chars if m in distractors else self.max_doc_chars,
                                   derive_seed(call_seed, m.id))
        order = [target.id] + [m.id for m in [*revisions, *distractors]]
        rng.shuffle(order)
        if skill in self.abstain_skills:
            variant = "unanswerable_only"
        elif self.context == "open_book" and rng.random() < self.unanswerable_rate:
            variant = "with_unanswerable"
        else:
            variant = "standard"
        return CallPlan(index, skill, difficulty, (target, *revisions, *distractors), variant,
                        {"windows": windows, "order": order, "revisions": [m.id for m in revisions]})

    # -- proposal hooks -----------------------------------------------------------------
    def build_prompt(self, *, difficulty: float, capability_hint: str, examples: Sequence[Any],
                     call_seed: int) -> str:
        plan = self.plan_for(call_seed)
        target = plan.materials[0]
        s, e = plan.extra["windows"][target.id]
        revisions = [(m, (m.text or "")[slice(*plan.extra["windows"][m.id])]) for m in plan.materials
                     if m.id in plan.extra["revisions"]]
        return proposal_prompt(self.pv, plan, (target.text or "")[s:e], difficulty=difficulty,
                               capability_hint=capability_hint, examples=examples, revisions=revisions)

    def parse(self, text: str, *, call_seed: int) -> Candidate | str:
        parsed = parse_proposal(text)
        if isinstance(parsed, str):
            return parsed
        lang = self.pv.language
        key = f"{self.plan_for(call_seed).materials[0].id}\n{normalize_value(parsed.question, lang)}\n" \
              f"{normalize_value(parsed.answer, lang)}"
        return Candidate(key, parsed)

    def build(self, cand: Candidate, ctx: ProposalContext) -> Built | Reject:
        p: ParsedQuestion = cand.payload
        pv, plan = self.pv, self.plan_for(ctx.seed)
        lang = pv.language
        target = plan.materials[0]
        text = target.text or ""
        ws, we = plan.extra["windows"][target.id]
        tokens = abstain_tokens(lang, pv.abstain)
        nq, na = normalize_value(p.question, lang), normalize_value(p.answer, lang)
        if len(nq) < MIN_QUESTION_CHARS or len(p.question) > MAX_QUESTION_CHARS:
            return Reject("invalid:question_length")
        if not na or len(na) > MAX_ANSWER_CHARS:
            return Reject("invalid:answer_length")
        if is_abstention(p.answer, tokens, lang):
            return Reject("invalid:answer_is_abstention")
        if na in nq:
            return Reject("invalid:answer_in_question")
        q_len = normalized_length(p.evidence)
        if q_len < MIN_EVIDENCE_CHARS:
            return Reject("invalid:evidence_too_short")
        if q_len > MAX_EVIDENCE_CHARS:
            return Reject("invalid:evidence_too_long")
        spans = [(s, e) for s, e in find_spans(text, p.evidence) if s >= ws and e <= we]
        if not spans:
            return Reject("invalid:evidence_not_found")
        if len(spans) > 1:
            return Reject("ambiguous:evidence_not_unique", (f"occurrences={len(spans)}",))
        s, e = spans[0]
        flags: list[str] = [VALIDATED]
        if na not in normalize_value(text[s:e], lang):
            if ordinal_of_step(p.answer, text[s:e], lang):  # "4番目" for a quote that is step 4 of a list
                flags.append("derived:ordinal")
            elif p.derivation is None or not check_derivation(p.derivation, text[s:e], p.answer, lang):
                return Reject("ambiguous:answer_not_in_evidence",
                              ("bad_derivation",) if p.derivation is not None else ())
            else:
                flags.append("derived")
        others = [(m, (m.text or "")[slice(*plan.extra["windows"][m.id])]) for m in plan.materials[1:]]
        for m, other in others:                      # a copy of the evidence elsewhere makes the citation ambiguous
            if find_spans(other, p.evidence) or near_copy(p.evidence, other):
                return Reject("ambiguous:evidence_in_other_document", (m.id,))
        for m in plan.materials:
            if m.id in plan.extra["revisions"]:
                if na in normalize_value((m.text or "")[slice(*plan.extra["windows"][m.id])], lang):
                    return Reject("ambiguous:value_in_other_revision")
                if not self._names_version(p.question, target.version, lang):
                    return Reject("ambiguous:version_not_named")

        off, stored = self._stored(text, ws, we)
        lineage = pv.lineage()
        base_spec: dict[str, Any] = {
            "type": TYPE, "version": VERSION, "scorer": self.scorer, "scorer_version": DocGroundedScorer.version,
            "profile": lineage, "skill": plan.skill, "language": lang, "abstain": list(tokens),
            "context": self.context, "question": p.question,
            "shown": [{"source_id": m.doc_id, "source_version": m.version, "material_id": m.id}
                      for m in self._ordered(plan)],
        }
        spec = {**base_spec, "answerable": True, "variant": "standard",
                "reference": {"value": p.answer, "source_id": target.doc_id, "source_aliases": [target.id],
                              "source_version": target.version, "span": [s - off, e - off]},
                "document": stored, "document_offset": off, "document_sha256": _sha(text),
                "derivation": p.derivation if "derived" in flags else None}
        reference_answer = json.dumps({"answer": p.answer, "source_id": target.doc_id, "version": target.version,
                                       "evidence": text[s:e]}, ensure_ascii=False)
        if not DocGroundedScorer().score(spec, reference_answer).passed:
            return Reject("invalid:reference_fails_scorer")
        docs = self._docs(plan, None)
        tasks = [self._task(spec, task_prompt(pv, p.question, docs, self.context, tokens[0]), ctx, pv)]
        if plan.variant == "unanswerable_only":
            tasks = []

        if plan.variant in ("with_unanswerable", "unanswerable_only"):
            red = redact(text[ws:we], s - ws, e - ws)
            shown = normalize_value(red, lang) + "".join(
                normalize_value((m.text or "")[slice(*plan.extra["windows"][m.id])], lang) for m in plan.materials[1:])
            survives = na in shown or bool(find_spans(red, p.evidence)) or near_copy(p.evidence, red) \
                or any(near_copy(p.evidence, other) for _, other in others)
            if survives and not tasks:
                return Reject("ambiguous:value_survives_redaction")
            if survives:
                flags.append("variant_skipped:value_survives_redaction")
            else:
                uspec = {**base_spec, "answerable": False, "variant": "evidence_removed", "reference": None,
                         "removed_span": [s, e], "document_sha256": _sha(text)}
                docs_u = self._docs(plan, red)
                tasks.append(self._task(uspec, task_prompt(pv, p.question, docs_u, self.context, tokens[0]), ctx, pv))
                flags.append("variant:unanswerable")
        return Built(tasks, {"question": p.question, "skill": plan.skill}, tuple(flags))

    # -- helpers -----------------------------------------------------------------------------
    @staticmethod
    def _names_version(question: str, version: str, lang: str) -> bool:
        q = normalize_value(question, lang)
        v = normalize_value(version, lang)
        return bool(v) and (f"第{v}版" in q or f"版{v}" in q or f"version{v}" in q.replace(" ", "")
                            or f"v{v}" in q.replace(" ", "") or (len(v) >= 4 and v in q))

    def _stored(self, text: str, ws: int, we: int) -> tuple[int, str]:
        if len(text) <= self.max_stored_chars:
            return 0, text
        lo, hi = max(0, ws - 2_000), min(len(text), we + 2_000)
        return lo, text[lo:hi]

    @staticmethod
    def _ordered(plan: CallPlan) -> list[MaterialView]:
        by_id = {m.id: m for m in plan.materials}
        return [by_id[i] for i in plan.extra["order"]]

    def _docs(self, plan: CallPlan, target_text: str | None) -> list[tuple[str, str, str | None]]:
        out = []
        target = plan.materials[0]
        for m in self._ordered(plan):
            if self.context != "open_book":
                out.append((m.doc_id, m.version, None))
                continue
            s, e = plan.extra["windows"][m.id]
            text = target_text if (m.id == target.id and target_text is not None) else (m.text or "")[s:e]
            out.append((m.doc_id, m.version, text))
        return out

    def _task(self, spec: dict[str, Any], prompt: str, ctx: ProposalContext, pv: ProfileView) -> Task:
        return Task(task_id="docqa-" + content_hash({"kind": KIND, "spec": spec, "prompt": prompt}), gen=ctx.gen,
                    domain=pv.id, kind=KIND, prompt=prompt, verifier_spec=spec, proposer_ckpt=ctx.ckpt,
                    seed=ctx.seed, novelty=ctx.novelty, est_difficulty=ctx.difficulty)

    # -- the operator's evaluation items -----------------------------------------------------------
    def eval_task(self, profile: Any, item: Any, context: Sequence[Any]) -> Task | str:
        """An operator's question (``question`` / ``prompt``, ``doc_id``, ``answer`` = {value, source_id,
        version} or an abstention word, ``evidence`` = {source_id, version, span}) as a task: every revision
        of its document in the same role is shown (open book), in version order; the reference span is the
        evidence quote's position in the cited version, which must occur there."""
        pv = ProfileView.of(profile)
        m = MaterialView.of(item)
        lang = pv.language
        tokens = abstain_tokens(lang, pv.abstain)
        verifier = dict(m.meta.get("verifier") or {})
        raw = getattr(item, "answer", None) if not isinstance(item, Mapping) else item.get("answer")
        doc_id = str(m.meta.get("doc_id") or "")
        docs = sorted((d for d in map(MaterialView.of, context)
                       if d.kind == "document" and (not doc_id or d.doc_id == doc_id) and (d.text or "").strip()),
                      key=lambda d: (_version_key(d.version), d.id))
        if not doc_id or not docs:
            return "no_document"
        value = raw.get("value") if isinstance(raw, Mapping) else raw
        if not isinstance(value, str | int | float) or isinstance(value, bool) or not str(value).strip():
            return "no_answer_value"
        value = str(value)
        answerable = not is_abstention(value, tokens, lang)
        shown = [{"source_id": d.doc_id, "source_version": d.version, "material_id": d.id} for d in docs]
        base_spec: dict[str, Any] = {
            "type": TYPE, "version": VERSION, "scorer": self.scorer, "scorer_version": DocGroundedScorer.version,
            "profile": pv.lineage(), "skill": (m.skill_ids or ("",))[0], "language": lang, "abstain": list(tokens),
            "context": self.context, "question": m.text, "shown": shown, "operator_item": m.id,
        }
        if answerable:
            ev = verifier.get("evidence") or {}
            sid = str(ev.get("source_id") or (raw.get("source_id") if isinstance(raw, Mapping) else "") or doc_id)
            ver = str(ev.get("version") or (raw.get("version") if isinstance(raw, Mapping) else "") or "")
            quote = ev.get("span") if isinstance(ev.get("span"), str) else ev.get("text")
            target = next((d for d in docs if d.doc_id == sid and d.version == ver), None)
            if target is None:
                return "cited_version_not_in_package"
            if not isinstance(quote, str) or not quote.strip():
                return "no_evidence_span"
            spans = find_spans(target.text or "", quote)
            if not spans:
                return "evidence_not_found"
            s, e = spans[0]
            spec = {**base_spec, "answerable": True, "variant": "operator",
                    "reference": {"value": value, "source_id": target.doc_id, "source_aliases": [target.id],
                                  "source_version": target.version, "span": [s, e]},
                    "document": target.text, "document_offset": 0, "document_sha256": _sha(target.text or ""),
                    "derivation": None}
            reference = json.dumps({"answer": value, "source_id": target.doc_id, "version": target.version,
                                    "evidence": (target.text or "")[s:e]}, ensure_ascii=False)
        else:
            spec = {**base_spec, "answerable": False, "variant": "operator", "reference": None}
            reference = json.dumps({"answer": tokens[0]}, ensure_ascii=False)
        if not DocGroundedScorer().score(spec, reference).passed:
            return "reference_fails_scorer"
        docs_shown = [(d.doc_id, d.version, d.text if self.context == "open_book" else None) for d in docs]
        prompt = task_prompt(pv, m.text or "", docs_shown, self.context, tokens[0])
        return Task(task_id="docqa-eval-" + content_hash({"kind": KIND, "spec": spec, "prompt": prompt}), gen=0,
                    domain=pv.id, kind=KIND, prompt=prompt, verifier_spec=spec, proposer_ckpt="", seed=0)

    # -- answers --------------------------------------------------------------------------------
    def verify(self, task: Task, attempt_text: str, *, attempt_id: str = "") -> Verdict:
        self._spec(task, TYPE)
        return scorers.score_answer(task.verifier_spec, attempt_text, attempt_id=attempt_id)
