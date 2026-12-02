from __future__ import annotations

import math


S0_COEFFICIENT = 1e-3


def resolve_target_support(
    n_hard: int,
    n_relaxed: int,
    budget_multiplier: float,
    budget_definition: str,
) -> int:
    if n_hard <= 0 or n_relaxed <= 0:
        raise ValueError("distribution sizes must be positive")
    if budget_multiplier <= 0.0:
        raise ValueError("budget_multiplier must be positive")
    n_eff = max(n_hard, n_relaxed)
    if budget_definition == "linear":
        nominal = budget_multiplier * n_eff
    elif budget_definition == "s0":
        nominal = (
            budget_multiplier
            * S0_COEFFICIENT
            * n_eff
            * math.log(n_eff) ** 4
        )
    else:
        raise ValueError("budget_definition must be linear or s0")
    return min(n_hard * n_relaxed, max(n_eff + 1, int(math.ceil(nominal))))
