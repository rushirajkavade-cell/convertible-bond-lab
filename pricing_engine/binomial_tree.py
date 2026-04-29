"""
Binomial-tree convertible bond pricer.

Model
-----
Cox-Ross-Rubinstein (CRR) lattice for the underlying stock:

    u   = exp(sigma * sqrt(dt))
    d   = 1 / u
    p   = (exp((r - q) * dt) - d) / (u - d)        risk-neutral up-prob

Pricing follows the **Tsiveriotis-Fernandes (1998)** decomposition. The
convertible's value V is split into two components:

    V = E + B

where
    E (the "equity / cash-on-conversion" part) is discounted at the
      risk-free rate r, because once converted there is no credit risk;
    B (the "bond / cash-from-redemption" part) is discounted at the
      credit-adjusted rate r + s, because those cash flows depend on
      the issuer not defaulting.

At each node we hold (E, B). Backward induction:

  Continuation:
      E_cont = exp(-r*dt)    * (p * E_up + (1-p) * E_down)
      B_cont = exp(-(r+s)*dt)* (p * B_up + (1-p) * B_down)
      V_cont = E_cont + B_cont

  Add accrued coupon to B (coupon is a "bond" cash flow):
      B_cont += coupon_at_step

  Decision at the node (American style):
      conv_value  = S_node * conversion_ratio
      put_value   = put_price (if puttable at this step)
      call_value  = call_price (if callable at this step and trigger met)

      1. Investor put       -> V = max(V_cont, put_value); split goes to B
      2. Issuer call         -> if V > call_value, issuer calls; investor
                                takes max(call_value, conv_value)
                                (issuer optimally calls when V > call_value)
      3. Voluntary conversion-> if conv_value > V, convert; V = conv_value,
                                E = conv_value, B = 0
      4. Otherwise           -> hold

The decision logic ordering matters and matches the legal structure:
- Put dates are usually known ex-ante and are the investor's right.
- Call notice is typically given on call dates; investor then converts
  or accepts call price.
- Voluntary conversion is the catch-all at any time during the
  conversion window.

References
----------
Tsiveriotis, K. & Fernandes, C. (1998). "Valuing Convertible Bonds with
Credit Risk." Journal of Fixed Income, 8(2), 95-102.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import math
import numpy as np

from .bond_pricer import BondTerms, cash_flows_for_tree


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CallSchedule:
    """
    Issuer call provision.

    callable_from   : earliest time (years) the issuer may call
    call_price      : redemption price (typically par or slightly above)
    soft_call_trigger: stock-price threshold for soft call. If set, the
                      issuer can only call when S >= soft_call_trigger.
                      (Set to 0 for a hard call — always exercisable.)
    """

    callable_from: float
    call_price: float
    soft_call_trigger: float = 0.0


@dataclass(frozen=True)
class PutSchedule:
    """
    Investor put provision.

    put_dates  : list of times (years) at which investor may put the bond
    put_price  : redemption price the investor receives
    """

    put_dates: Tuple[float, ...]
    put_price: float


@dataclass(frozen=True)
class ConvertibleBond:
    """
    Full specification of a convertible bond.

    Note: conversion is assumed to be allowed at every node from t=0 to
    maturity. Add a `conversion_start` field if you need a delay window.
    """

    bond_terms: BondTerms
    conversion_ratio: float          # Shares per bond (face_value / conversion_price)
    call: Optional[CallSchedule] = None
    put: Optional[PutSchedule] = None

    @property
    def conversion_price(self) -> float:
        """Implicit per-share conversion price."""
        return self.bond_terms.face_value / self.conversion_ratio


@dataclass
class PricingResult:
    """Output of the CB pricer."""

    fair_value: float
    bond_floor: float
    parity: float
    option_value: float            # fair_value - bond_floor (can be negative)
    delta: Optional[float] = None
    gamma: Optional[float] = None
    vega: Optional[float] = None
    theta: Optional[float] = None
    rho: Optional[float] = None
    # Decision grid: same shape as price grid; values:
    #   0 = HOLD, 1 = CONVERT, 2 = CALLED, 3 = PUT
    decision_grid: Optional[np.ndarray] = None
    stock_grid: Optional[np.ndarray] = None
    value_grid: Optional[np.ndarray] = None
    times: Optional[np.ndarray] = None


# Decision codes
HOLD, CONVERT, CALLED, PUT = 0, 1, 2, 3


# ---------------------------------------------------------------------------
# Core pricer
# ---------------------------------------------------------------------------


def price_convertible(
    cb: ConvertibleBond,
    spot: float,
    volatility: float,
    risk_free_rate: float,
    credit_spread: float = 0.0,
    dividend_yield: float = 0.0,
    steps: int = 500,
    return_grids: bool = False,
) -> PricingResult:
    """
    Price a convertible bond with the Tsiveriotis-Fernandes binomial tree.

    Parameters
    ----------
    cb              : ConvertibleBond specification
    spot            : current stock price S0
    volatility      : annualised stock volatility sigma
    risk_free_rate  : continuous-compounding risk-free rate r
    credit_spread   : continuous-compounding credit spread s
    dividend_yield  : continuous-compounding dividend yield q
    steps           : number of time steps in the lattice (more = more
                      accurate; 500 is a good default for 5y)
    return_grids    : if True, returns the full S, V, decision grids
                      (useful for plotting the conversion boundary)
    """
    if steps < 1:
        raise ValueError("steps must be >= 1")
    if volatility < 0:
        raise ValueError("volatility must be non-negative")
    if spot <= 0:
        raise ValueError("spot must be positive")

    T = cb.bond_terms.maturity
    dt = T / steps
    sqrt_dt = math.sqrt(dt)

    u = math.exp(volatility * sqrt_dt) if volatility > 0 else 1.0 + 1e-12
    d = 1.0 / u
    disc_rf = math.exp(-risk_free_rate * dt)
    disc_cs = math.exp(-(risk_free_rate + credit_spread) * dt)
    growth = math.exp((risk_free_rate - dividend_yield) * dt)
    p = (growth - d) / (u - d) if (u - d) != 0 else 0.5
    p = max(0.0, min(1.0, p))   # clamp to avoid tiny numerical leaks

    # Tree times: t_i = i * dt for i = 0..steps
    times = np.linspace(0.0, T, steps + 1)
    coupon_at_step = cash_flows_for_tree(cb.bond_terms, times.tolist())

    # ------------------------------------------------------------------
    # Stock price grid (full lattice, for plotting & decision boundary).
    # S[i, j] = stock price at time step i, j up-moves out of i.
    # ------------------------------------------------------------------
    S = np.zeros((steps + 1, steps + 1))
    for i in range(steps + 1):
        for j in range(i + 1):
            S[i, j] = spot * (u ** j) * (d ** (i - j))

    # Equity & bond components, plus full value grid for output
    E = np.zeros(steps + 1)   # equity-like part at the current time slice
    B = np.zeros(steps + 1)   # bond-like part at the current time slice
    V_grid: Optional[np.ndarray] = (
        np.zeros((steps + 1, steps + 1)) if return_grids else None
    )
    decision_grid: Optional[np.ndarray] = (
        np.zeros((steps + 1, steps + 1), dtype=np.int8) if return_grids else None
    )

    face = cb.bond_terms.face_value
    cr = cb.conversion_ratio

    # ------------------------------------------------------------------
    # Terminal payoff at t = T
    # ------------------------------------------------------------------
    final_coupon = coupon_at_step[-1]
    for j in range(steps + 1):
        s_node = S[steps, j]
        conv_value = s_node * cr
        redemption = face + final_coupon  # principal + last coupon
        if conv_value > redemption:
            # Convert at maturity
            E[j] = conv_value
            B[j] = 0.0
            if decision_grid is not None:
                decision_grid[steps, j] = CONVERT
        else:
            # Receive principal + last coupon
            E[j] = 0.0
            B[j] = redemption
            if decision_grid is not None:
                decision_grid[steps, j] = HOLD
        if V_grid is not None:
            V_grid[steps, j] = E[j] + B[j]

    # ------------------------------------------------------------------
    # Backward induction
    # ------------------------------------------------------------------
    for i in range(steps - 1, -1, -1):
        t = times[i]
        coupon = coupon_at_step[i]
        is_callable = cb.call is not None and t >= cb.call.callable_from
        # Put: investor can put if t is at (or just before) a put date.
        # We allow put within half-step tolerance of a scheduled date.
        put_active = False
        if cb.put is not None:
            for pd_t in cb.put.put_dates:
                if abs(t - pd_t) <= 0.5 * dt + 1e-9:
                    put_active = True
                    break

        for j in range(i + 1):
            # Continuation values via risk-neutral expectation
            E_cont = disc_rf * (p * E[j + 1] + (1.0 - p) * E[j])
            B_cont = disc_cs * (p * B[j + 1] + (1.0 - p) * B[j])

            # Coupon falls into the bond ("debt") leg
            B_cont = B_cont + coupon

            V_cont = E_cont + B_cont
            s_node = S[i, j]
            conv_value = s_node * cr

            decision = HOLD
            V = V_cont
            E_new = E_cont
            B_new = B_cont

            # 1. Investor put — investor takes max(V_cont, put_price)
            if put_active and cb.put is not None:
                if cb.put.put_price > V:
                    V = cb.put.put_price
                    # Put cash is a debt-like flow (issuer credit-dependent)
                    E_new = 0.0
                    B_new = cb.put.put_price
                    decision = PUT

            # 2. Issuer call — issuer optimally calls when V > call_price
            #    AND the soft-call trigger (if any) is satisfied.
            #    On call, investor's payoff is max(call_price, conv_value).
            if is_callable and cb.call is not None:
                trigger_ok = (
                    cb.call.soft_call_trigger <= 0.0
                    or s_node >= cb.call.soft_call_trigger
                )
                if trigger_ok and cb.call.call_price < V:
                    payoff = max(cb.call.call_price, conv_value)
                    V = payoff
                    if conv_value >= cb.call.call_price:
                        # Investor converts upon call notice
                        E_new = conv_value
                        B_new = 0.0
                    else:
                        E_new = 0.0
                        B_new = cb.call.call_price
                    decision = CALLED

            # 3. Voluntary conversion — investor takes parity if better
            if conv_value > V:
                V = conv_value
                E_new = conv_value
                B_new = 0.0
                decision = CONVERT

            E[j] = E_new
            B[j] = B_new

            if V_grid is not None:
                V_grid[i, j] = V
            if decision_grid is not None:
                decision_grid[i, j] = decision

    fair_value = E[0] + B[0]
    parity = spot * cr

    from .bond_pricer import bond_floor as _bond_floor
    bf = _bond_floor(cb.bond_terms, risk_free_rate, credit_spread)

    result = PricingResult(
        fair_value=fair_value,
        bond_floor=bf,
        parity=parity,
        option_value=fair_value - bf,
    )
    if return_grids:
        result.decision_grid = decision_grid
        result.stock_grid = S
        result.value_grid = V_grid
        result.times = times
    return result


# ---------------------------------------------------------------------------
# Conversion-probability analysis
# ---------------------------------------------------------------------------


def conversion_probability(
    cb: ConvertibleBond,
    spot: float,
    volatility: float,
    risk_free_rate: float,
    credit_spread: float = 0.0,
    dividend_yield: float = 0.0,
    steps: int = 500,
) -> Dict[str, float]:
    """
    Estimate the risk-neutral probability that the bond ends up CONVERTED
    (voluntarily or via call-forced conversion) before/at maturity.

    Method: roll forward the risk-neutral probability mass through the
    lattice. At each node, if the optimal decision was CONVERT or CALLED-
    with-conversion-payoff, mark that mass as "converted" and stop
    propagating it further.

    Returns a dict with:
        prob_convert : P(convert | risk-neutral)
        prob_called  : P(called away for cash | risk-neutral)
        prob_put     : P(investor exercises put | risk-neutral)
        prob_redeem  : P(held to maturity, redeemed at par | risk-neutral)
    """
    res = price_convertible(
        cb,
        spot=spot,
        volatility=volatility,
        risk_free_rate=risk_free_rate,
        credit_spread=credit_spread,
        dividend_yield=dividend_yield,
        steps=steps,
        return_grids=True,
    )
    assert res.decision_grid is not None and res.stock_grid is not None

    decisions = res.decision_grid
    S = res.stock_grid
    n = decisions.shape[0]  # = steps + 1

    # Risk-neutral up-probability
    T = cb.bond_terms.maturity
    dt = T / (n - 1)
    sqrt_dt = math.sqrt(dt)
    u = math.exp(volatility * sqrt_dt) if volatility > 0 else 1.0 + 1e-12
    d = 1.0 / u
    growth = math.exp((risk_free_rate - dividend_yield) * dt)
    p = (growth - d) / (u - d) if (u - d) != 0 else 0.5
    p = max(0.0, min(1.0, p))

    # mass[i, j] = risk-neutral prob of being alive at node (i, j)
    mass = np.zeros_like(S)
    mass[0, 0] = 1.0

    p_convert = 0.0
    p_called = 0.0
    p_put = 0.0

    cr = cb.conversion_ratio

    for i in range(n):
        for j in range(i + 1):
            m = mass[i, j]
            if m == 0.0:
                continue
            dec = decisions[i, j]
            s = S[i, j]
            conv_value = s * cr

            if i == n - 1:
                # Terminal — decision is either CONVERT or HOLD (=redeem)
                if dec == CONVERT:
                    p_convert += m
                # HOLD at terminal = redeemed at par (counted later)
                continue

            if dec == CONVERT:
                p_convert += m
            elif dec == CALLED:
                # If the investor would convert on call notice, count as convert
                if conv_value >= (cb.call.call_price if cb.call else 0.0):
                    p_convert += m
                else:
                    p_called += m
            elif dec == PUT:
                p_put += m
            else:
                # HOLD — propagate forward
                if i + 1 < n:
                    mass[i + 1, j + 1] += m * p           # up move
                    mass[i + 1, j] += m * (1.0 - p)       # down move

    # Anything left = held to maturity and redeemed at par
    p_redeem = max(0.0, 1.0 - p_convert - p_called - p_put)

    return {
        "prob_convert": p_convert,
        "prob_called": p_called,
        "prob_put": p_put,
        "prob_redeem": p_redeem,
    }


# ---------------------------------------------------------------------------
# Strategy recommendation
# ---------------------------------------------------------------------------


def recommend_strategy(
    cb: ConvertibleBond,
    spot: float,
    volatility: float,
    risk_free_rate: float,
    credit_spread: float = 0.0,
    dividend_yield: float = 0.0,
    market_price: Optional[float] = None,
    steps: int = 500,
) -> Dict[str, object]:
    """
    Produce a high-level strategy recommendation based on theoretical
    fair value, parity, bond floor, and (optionally) market price.

    Recommendations are heuristic but track standard CB-trader intuition.
    """
    res = price_convertible(
        cb,
        spot,
        volatility,
        risk_free_rate,
        credit_spread,
        dividend_yield,
        steps=steps,
    )
    probs = conversion_probability(
        cb, spot, volatility, risk_free_rate, credit_spread, dividend_yield, steps=steps
    )

    parity = res.parity
    bf = res.bond_floor
    fv = res.fair_value

    # "Moneyness" of the conversion option
    if parity > 1.05 * fv:
        # Parity exceeds the theoretical fair value — convert now if allowed
        action = "CONVERT"
        rationale = (
            f"Parity ({parity:,.2f}) exceeds fair value ({fv:,.2f}). "
            f"Voluntary conversion is optimal."
        )
    elif parity > bf and probs["prob_convert"] > 0.5:
        action = "HOLD (in-the-money, expect conversion)"
        rationale = (
            f"Parity ({parity:,.2f}) > bond floor ({bf:,.2f}); "
            f"P(convert)={probs['prob_convert']:.0%}. Equity-sensitive — "
            f"hold for upside, monitor for issuer call."
        )
    elif parity < 0.7 * bf:
        action = "HOLD (busted convertible — bond-like)"
        rationale = (
            f"Parity ({parity:,.2f}) is well below bond floor ({bf:,.2f}). "
            f"Behaves like a corporate bond; collect coupons."
        )
    else:
        action = "HOLD (balanced)"
        rationale = (
            f"Parity ({parity:,.2f}) near bond floor ({bf:,.2f}). "
            f"Balanced exposure to both equity upside and credit floor."
        )

    rich_cheap = None
    if market_price is not None:
        diff = market_price - fv
        pct = diff / fv * 100 if fv > 0 else 0.0
        if abs(pct) < 1.0:
            rich_cheap = f"Market price approximately fair ({pct:+.1f}%)."
        elif pct < -1.0:
            rich_cheap = (
                f"Market price {market_price:,.2f} is {-pct:.1f}% CHEAP "
                f"vs. theoretical {fv:,.2f} — potential long opportunity."
            )
        else:
            rich_cheap = (
                f"Market price {market_price:,.2f} is {pct:.1f}% RICH "
                f"vs. theoretical {fv:,.2f} — consider trim/short hedge."
            )

    return {
        "action": action,
        "rationale": rationale,
        "fair_value": fv,
        "bond_floor": bf,
        "parity": parity,
        "option_value": res.option_value,
        "probabilities": probs,
        "rich_cheap": rich_cheap,
    }
