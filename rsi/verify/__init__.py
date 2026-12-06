"""Deterministic verifiers (docs/PLAN.md §4.5).

Submodules are imported explicitly by callers:

- ``rsi.verify.sandbox``     — bubblewrap sandbox for untrusted Python
- ``rsi.verify.exec_check``  — hidden-test and AZR (program, input) checks
- ``rsi.verify.sympy_check`` — final-answer comparison for maths
- ``rsi.verify.z3_check``    — claimed satisfying assignment vs constraints
"""
