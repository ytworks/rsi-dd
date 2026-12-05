"""Task families of the self-play curriculum (docs/PLAN.md §4.3).

Use ``rsi.curriculum.registry`` to reach them; the modules here are the implementations:

- ``base``      — the ``TaskFamily`` interface, the shared proposal loop, state kept between generations
- ``azr``       — code triples (wraps ``rsi.curriculum.proposer`` / ``azr_tasks``)
- ``bugfix``    — repair a mutated function; tests accepted by mutation score
- ``logic_z3``  — constraint puzzles checked with Z3
- ``math_sympy``— exact computations checked with SymPy
- ``tool_use``  — questions about a simulated world answered through tool calls
- ``lean``      — Lean 4 propositions (needs a ``lean`` binary; reports itself unavailable otherwise)
- ``testing``   — a scripted stand-in for the model client, for tests

``_z3_worker`` and ``_math_worker`` are the subprocess sides of the logic and math families.
"""
