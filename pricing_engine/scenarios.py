"""
Scenario analysis for convertible bonds.

Bumps the relevant market variables and re-prices the CB to estimate
the P&L impact under each scenario. Useful for risk reporting and for
the "strategy game" component of the lab.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .binomial_tree import ConvertibleBond, price_convertible


@dataclass(frozen=True)
class Scenario:
    """A single market-state shock."""

    name: str
    spot_shock_pct: float = 0.0    # e.g. 0.20 = +20% on spot
    vol_shock_abs: float = 0.0     # e.g. 0.10 = +10 vol points (additive)
    rate_shock_abs: float = 0.0    # e.g. 0.0050 = +50bp on r
    spread_shock_abs: float = 0.0  # e.g. 0.0100 = +100bp on credit spread
    description: str = ""


# Default scenario set (matches the project doc)
DEFAULT_SCENARIOS: List[Scenario] = [
    Scenario(
        name="Bull (+20% stock)",
        spot_shock_pct=0.20,
        description="Stock rallies 20%; conversion option moves further into the money.",
    ),
    Scenario(
        name="Bear (-20% stock)",
        spot_shock_pct=-0.20,
        description="Stock drops 20%; CB falls back toward bond floor.",
    ),
    Scenario(
        name="Vol spike (+10 vol pts)",
        vol_shock_abs=0.10,
        description="Implied volatility jumps 10 points — vega gain.",
    ),
    Scenario(
        name="Vol crush (-10 vol pts)",
        vol_shock_abs=-0.10,
        description="Implied volatility falls 10 points — vega loss.",
    ),
    Scenario(
        name="Rates +100bp",
        rate_shock_abs=0.01,
        description="Risk-free curve shifts up 100bp; bond floor falls.",
    ),
    Scenario(
        name="Credit widen +200bp",
        spread_shock_abs=0.02,
        description="Issuer credit spread widens 200bp; bond floor falls hard.",
    ),
    Scenario(
        name="Crisis (stock -30%, vol +20, spread +300bp)",
        spot_shock_pct=-0.30,
        vol_shock_abs=0.20,
        spread_shock_abs=0.03,
        description="Risk-off shock — equity selloff, vol spike, credit widening.",
    ),
]


@dataclass
class ScenarioResult:
    name: str
    description: str
    base_price: float
    scenario_price: float
    pnl: float
    pnl_pct: float


def run_scenarios(
    cb: ConvertibleBond,
    spot: float,
    volatility: float,
    risk_free_rate: float,
    credit_spread: float = 0.0,
    dividend_yield: float = 0.0,
    scenarios: Optional[List[Scenario]] = None,
    steps: int = 400,
) -> List[ScenarioResult]:
    """Re-price the CB under each scenario and return P&L."""
    scens = scenarios if scenarios is not None else DEFAULT_SCENARIOS

    base = price_convertible(
        cb,
        spot=spot,
        volatility=volatility,
        risk_free_rate=risk_free_rate,
        credit_spread=credit_spread,
        dividend_yield=dividend_yield,
        steps=steps,
    ).fair_value

    out: List[ScenarioResult] = []
    for s in scens:
        new_spot = spot * (1.0 + s.spot_shock_pct)
        new_vol = max(volatility + s.vol_shock_abs, 1e-4)
        new_r = risk_free_rate + s.rate_shock_abs
        new_cs = max(credit_spread + s.spread_shock_abs, 0.0)

        v = price_convertible(
            cb,
            spot=new_spot,
            volatility=new_vol,
            risk_free_rate=new_r,
            credit_spread=new_cs,
            dividend_yield=dividend_yield,
            steps=steps,
        ).fair_value

        pnl = v - base
        pnl_pct = pnl / base * 100.0 if base > 0 else 0.0
        out.append(
            ScenarioResult(
                name=s.name,
                description=s.description,
                base_price=base,
                scenario_price=v,
                pnl=pnl,
                pnl_pct=pnl_pct,
            )
        )
    return out


def sensitivity_heatmap(
    cb: ConvertibleBond,
    spot: float,
    volatility: float,
    risk_free_rate: float,
    credit_spread: float = 0.0,
    dividend_yield: float = 0.0,
    spot_range: tuple = (-0.30, 0.30),  # relative
    vol_range: tuple = (-0.15, 0.15),   # absolute vol points
    grid_size: int = 11,
    steps: int = 250,
):
    """
    Build a 2-D grid of CB fair value over (spot, volatility) shocks.

    Returns
    -------
    spots : 1-D np.ndarray of stock prices
    vols  : 1-D np.ndarray of volatilities
    Z     : 2-D np.ndarray, Z[i, j] = price at (vols[i], spots[j])
    """
    import numpy as np

    spots = spot * (1.0 + np.linspace(spot_range[0], spot_range[1], grid_size))
    vols = volatility + np.linspace(vol_range[0], vol_range[1], grid_size)
    vols = np.clip(vols, 0.01, None)

    Z = np.zeros((grid_size, grid_size))
    for i, v in enumerate(vols):
        for j, S in enumerate(spots):
            Z[i, j] = price_convertible(
                cb,
                spot=float(S),
                volatility=float(v),
                risk_free_rate=risk_free_rate,
                credit_spread=credit_spread,
                dividend_yield=dividend_yield,
                steps=steps,
            ).fair_value
    return spots, vols, Z
