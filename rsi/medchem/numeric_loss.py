"""Public compatibility imports for the native training-only objective."""

from .numeric_objective import (
    AUX_SHARE,
    BINS,
    ENDPOINT_SLOTS,
    NumericInput,
    NumericObjective,
    distance_loss,
    endpoint_slot,
    has_tags,
    log_value,
    make_head,
    ordinal_loss,
    ranking_loss,
    reserve,
    selection_loss,
    supports,
)

__all__ = [
    "AUX_SHARE",
    "BINS",
    "ENDPOINT_SLOTS",
    "NumericInput",
    "NumericObjective",
    "distance_loss",
    "endpoint_slot",
    "has_tags",
    "log_value",
    "make_head",
    "ordinal_loss",
    "ranking_loss",
    "reserve",
    "selection_loss",
    "supports",
]
