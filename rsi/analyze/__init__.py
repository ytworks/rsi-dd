"""Capability analysis (docs/PLAN.md §4.2): what the previous generation's records say about
the model, computed by fixed rules from attempts, verdicts and their metadata.

    failure_taxonomy   why an answer failed (verifier flags, token cap, repetition in the text)
    capability         pass rates, cost, self-correction, budget curves -> profile and proposer hint
    diagnostic         the current checkpoint on a fresh procedural `diag` sample -> part of the profile

Nothing here asks the model anything or reads what the model says about itself.
"""
