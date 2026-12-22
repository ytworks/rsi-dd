"""Narrow, reviewed compatibility for persisted MedChem-Local-v3 comparisons.

Never migrate a suite by merely matching its display name, generation or task
count. Any unreviewed change to a module or runtime file takes its own identity.
"""

# Only ownership/publication or META-only cancellation changed. Keep the exact
# 41e5432 scoring identity (right) for these exact transport revisions (left).
# There is no wildcard by module, task family, timestamp or release number.
_TRANSPORTS = {
    # Only shadow._run supplies the optional allocation callback. Evaluation
    # still uses the original health loop, activation and inference path.
    "rsi/medchem/inference.py": (
        "8d563f2d8c0971f18b90335f99157bc271fa5a23798401454010b9409dd75986",
        "72503102582349e769a12ef603f27c602ddb0134a5779bd40d2ba6d9e12f6c1d",
    ),
    "rsi/medchem/assessment.py": (
        "6b552201913fcaa650a0e96d3fd91359c46246310aaa675dbdf0283b202c8571",
        "510d1104ec1eab6c098ca53bcce23314b2e8be8bc28b61464042c30dcb7f1567",
    ),
    "rsi/medchem/evaluation.py": (
        "100c2ef41d8fc72b98983b3cb42cb1f6a0a8c5d20c1eb1e70a09053bdc1e79f6",
        "11465edb79da6726625aafd1d2548f3bcc7f059f2c000f2aa8f9f9fed63b61e1",
    ),
    "docker/medchem.yaml": (
        "45da86567612f5bb2b1a55bf330e8eb29661d43f8a6a49711ddfe163a5ef4c5a",
        "a143029ccdf3fbb2d78464825e994d9c121d26cb8f14ba0be53592586a1e133d",
    ),
}

# f33d792 -> 41e5432 changed tasks.py only when native_training=True.
# The evaluator never sets that flag. Both *complete* protocol digests are
# pinned, so changes to any scorer, runtime setting, seed or data still fail.
_F33D792 = "2ea372a98dcea5f6e682119bec1f7d2ce237272675b788a1b8e1ff6bf6f7222f"
_41E5432 = "4138950c3a082d9a9f6bedbc75bcff13bbae4cf06702936577e3b0665a05f5b6"


def surface(file, fingerprint):
    change = _TRANSPORTS.get(file)
    return change[1] if change and fingerprint == change[0] else fingerprint


def predecessors(protocol):
    return (_F33D792,) if protocol == _41E5432 else ()
