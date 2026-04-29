"""Convertible bond pricing engine — Tsiveriotis-Fernandes binomial tree."""

from .bond_pricer import (
    BondTerms,
    bond_floor,
    cash_flows_for_tree,
    macaulay_duration,
    yield_to_maturity,
)
from .binomial_tree import (
    CALLED,
    CONVERT,
    CallSchedule,
    ConvertibleBond,
    HOLD,
    PUT,
    PricingResult,
    PutSchedule,
    conversion_probability,
    price_convertible,
    recommend_strategy,
)
from .greeks import Greeks, compute_greeks
from .scenarios import (
    DEFAULT_SCENARIOS,
    Scenario,
    ScenarioResult,
    run_scenarios,
    sensitivity_heatmap,
)

__all__ = [
    "BondTerms",
    "bond_floor",
    "cash_flows_for_tree",
    "macaulay_duration",
    "yield_to_maturity",
    "CALLED",
    "CONVERT",
    "CallSchedule",
    "ConvertibleBond",
    "HOLD",
    "PUT",
    "PricingResult",
    "PutSchedule",
    "conversion_probability",
    "price_convertible",
    "recommend_strategy",
    "Greeks",
    "compute_greeks",
    "DEFAULT_SCENARIOS",
    "Scenario",
    "ScenarioResult",
    "run_scenarios",
    "sensitivity_heatmap",
]
