"""Target domains chosen at run time (docs/DOMAINS.md; owner's instruction 1/2).

A domain profile (``configs/domains/<id>.yaml``) says what the specialised model is for, its skill
taxonomy, input / output contract, data sources with provenance and licence, allowed tools, the
registered scorer and task families, and what promotion needs. ``rsi.domain.profile`` loads and
checks it; ``rsi.domain.data`` imports its data into training-side material and an evaluation package
for the eval box; ``rsi.domain.scorers`` / ``rsi.domain.tools`` / ``rsi.domain.registry`` hold the
implementations a profile may name.
"""
