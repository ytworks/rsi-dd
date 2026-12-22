"""HumanEval+ (EvalPlus). See ``evalplus`` for the format and the scoring rules."""
from rsi.eval.benchmarks.evalplus import HUMANEVAL as NAME
from rsi.eval.benchmarks.evalplus import load_humaneval_plus as load
from rsi.eval.benchmarks.evalplus import score

__all__ = ["NAME", "load", "score"]
