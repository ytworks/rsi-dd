"""Meta-Improvement Controller (docs/PLAN.md §4.8).

    strategy_schema   the whitelist of tunable strategy fields: `StrategySpace`, `Strategy`
    guard             `MetaDevGuard`: rounded aggregates of meta_dev only, with a persisted query cap
    controller        `MetaController`: prompt, defensive parser, trial plan, decision, records
    bandit            `ChoiceBandit`: optional memory that biases the random-search baseline
    stage             `MetaStage`: adapter to the orchestrator's META stage (imports rsi.orchestrator)
    testing           scripted client and synthetic trial runner for GPU-free tests
"""
