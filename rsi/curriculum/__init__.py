"""Self-play curriculum generator (docs/PLAN.md §4.3).

- ``rsi.curriculum.azr_tasks`` — Absolute-Zero-style code tasks and their verifier
- ``rsi.curriculum.proposer``  — the model proposes programs; we validate and deduplicate
- ``rsi.curriculum.frontier``  — capability-frontier score, proposer reward, difficulty control
"""
