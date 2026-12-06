"""MBPP+ (EvalPlus). See ``evalplus`` for the format and the scoring rules."""
from rsi.eval.benchmarks.evalplus import MBPP as NAME
from rsi.eval.benchmarks.evalplus import load_mbpp_plus as load
from rsi.eval.benchmarks.evalplus import score

__all__ = ["NAME", "load", "score"]
