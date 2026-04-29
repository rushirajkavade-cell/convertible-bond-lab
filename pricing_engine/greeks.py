"""
Greeks for convertible bonds via central finite differences.

Why finite differences (and not closed-form)?
- The CB has American features (call, put, voluntary conversion) and a
  credit spread — there is no clean closed-form analogue to Black-Scholes
  Greeks. Bumping the inputs and re-pricing is robust and standard.

Greeks computed:
  Delta  : dV/dS
  Gamma  : d2V/dS2
  Vega   : dV/dsigma   (per 1% absolute vol change reported separately)
  Theta  : -dV/dT      (per day decay reported separately)
  Rho    : dV/dr

Bump sizes are chosen to balance discretisation error and noise from
the finite tree. Smaller bumps amplify lattice noise; larger bumps
amplify truncation error.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .binomial_tree import ConvertibleBond, price_convertible


@dataclass(frozen=True)
class Greeks:
    delta: float
    gamma: float
    vega: float        # per 1.00 (i.e. 100 vol-points) change in sigma
    vega_1pct: float   # per 1 vol-point (0.01) change in sigma
    theta: float       # per year
    theta_per_day: float
    rho: float         # per 1.00 change in r
    rho_1bp: float     # per 1bp (0.0001) change in r


def compute_greeks(
    cb: ConvertibleBond,
    spot: float,
    volatility: float,
    risk_free_rate: float,
    credit_spread: float = 0.0,
    dividend_yield: float = 0.0,
    steps: int = 400,
    spot_bump_rel: float = 0.01,    # 1% of spot
    vol_bump: float = 0.01,         # 1 vol-point
    rate_bump: float = 0.0001,      # 1 basis point
    time_bump: float = 1.0 / 365.0, # 1 day
) -> Greeks:
    """
    Compute all Greeks via central finite differences. Theta uses a
    forward difference (we can't go backwards in time).
    """

    def _price(
        S: float,
        sig: float,
        r: float,
        T_override: Optional[float] = None,
    ) -> float:
        # When bumping time, we shrink the bond's maturity by `time_bump`.
        if T_override is not None:
            from .bond_pricer import BondTerms
            new_terms = BondTerms(
                face_value=cb.bond_terms.face_value,
                coupon_rate=cb.bond_terms.coupon_rate,
                maturity=T_override,
                coupons_per_year=cb.bond_terms.coupons_per_year,
            )
            cb_t = ConvertibleBond(
                bond_terms=new_terms,
                conversion_ratio=cb.conversion_ratio,
                call=cb.call,
                put=cb.put,
            )
            return price_convertible(
                cb_t,
                spot=S,
                volatility=sig,
                risk_free_rate=r,
                credit_spread=credit_spread,
                dividend_yield=dividend_yield,
                steps=steps,
            ).fair_value
        return price_convertible(
            cb,
            spot=S,
            volatility=sig,
            risk_free_rate=r,
            credit_spread=credit_spread,
            dividend_yield=dividend_yield,
            steps=steps,
        ).fair_value

    h_S = max(spot * spot_bump_rel, 1e-4)
    V_up = _price(spot + h_S, volatility, risk_free_rate)
    V_dn = _price(spot - h_S, volatility, risk_free_rate)
    V_0 = _price(spot, volatility, risk_free_rate)

    delta = (V_up - V_dn) / (2.0 * h_S)
    gamma = (V_up - 2.0 * V_0 + V_dn) / (h_S * h_S)

    V_vol_up = _price(spot, volatility + vol_bump, risk_free_rate)
    V_vol_dn = _price(spot, max(volatility - vol_bump, 1e-6), risk_free_rate)
    vega_per_unit = (V_vol_up - V_vol_dn) / (2.0 * vol_bump)
    vega_1pct = vega_per_unit * 0.01

    V_r_up = _price(spot, volatility, risk_free_rate + rate_bump)
    V_r_dn = _price(spot, volatility, risk_free_rate - rate_bump)
    rho_per_unit = (V_r_up - V_r_dn) / (2.0 * rate_bump)
    rho_1bp = rho_per_unit * 0.0001

    # Theta: forward difference — shrink time by time_bump
    new_T = max(cb.bond_terms.maturity - time_bump, 1e-6)
    V_t_fwd = _price(spot, volatility, risk_free_rate, T_override=new_T)
    theta_per_year = (V_t_fwd - V_0) / time_bump
    theta_per_day = theta_per_year / 365.0

    return Greeks(
        delta=delta,
        gamma=gamma,
        vega=vega_per_unit,
        vega_1pct=vega_1pct,
        theta=theta_per_year,
        theta_per_day=theta_per_day,
        rho=rho_per_unit,
        rho_1bp=rho_1bp,
    )
