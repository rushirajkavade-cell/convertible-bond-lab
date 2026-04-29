"""
Bond pricer: computes the "bond floor" (a.k.a. investment value, straight
bond value) of a convertible.

The bond floor is the present value of the bond's contractual cash flows
(coupons + principal) discounted at the credit-adjusted yield, which is
the risk-free rate plus a credit spread reflecting issuer default risk.

This is the lower bound of the convertible's value: if the option to
convert is worthless (deep out-of-money), the CB still pays bond cash
flows, so it must be worth at least the discounted PV of those flows.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import List, Tuple


@dataclass(frozen=True)
class BondTerms:
    """Static terms of a bond (or the bond component of a convertible)."""

    face_value: float          # Par value, typically 1000
    coupon_rate: float         # Annual coupon rate as decimal (e.g. 0.04 = 4%)
    maturity: float            # Years to maturity
    coupons_per_year: int = 2  # 2 = semi-annual, 1 = annual

    def coupon_payment(self) -> float:
        """Cash amount of a single coupon payment."""
        return self.face_value * self.coupon_rate / self.coupons_per_year

    def coupon_dates(self) -> List[float]:
        """
        Return list of coupon payment dates (in years from now).

        Convention: coupons are paid at end of each period. The last
        coupon coincides with maturity.
        """
        n = int(round(self.maturity * self.coupons_per_year))
        if n <= 0:
            return []
        dt = 1.0 / self.coupons_per_year
        return [(i + 1) * dt for i in range(n)]


def bond_floor(
    terms: BondTerms,
    risk_free_rate: float,
    credit_spread: float = 0.0,
) -> float:
    """
    Present value of a straight bond's cash flows.

    Discount rate y = risk_free_rate + credit_spread (continuous compounding).

    Returns
    -------
    Float price of the bond floor.
    """
    y = risk_free_rate + credit_spread
    coupon = terms.coupon_payment()
    pv = 0.0
    for t in terms.coupon_dates():
        pv += coupon * math.exp(-y * t)
    # Principal at maturity
    pv += terms.face_value * math.exp(-y * terms.maturity)
    return pv


def yield_to_maturity(
    terms: BondTerms,
    market_price: float,
    tol: float = 1e-8,
    max_iter: int = 200,
) -> float:
    """
    Solve for the continuous-compounding yield that makes the bond's PV
    equal to `market_price`. Bisection — robust, no derivative needed.
    """
    lo, hi = -0.50, 2.00  # generous bounds
    f_lo = bond_floor(terms, lo, 0.0) - market_price
    f_hi = bond_floor(terms, hi, 0.0) - market_price
    if f_lo * f_hi > 0:
        # Price outside reasonable yield range
        return float("nan")

    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        f_mid = bond_floor(terms, mid, 0.0) - market_price
        if abs(f_mid) < tol:
            return mid
        if f_lo * f_mid < 0:
            hi, f_hi = mid, f_mid
        else:
            lo, f_lo = mid, f_mid
    return 0.5 * (lo + hi)


def macaulay_duration(
    terms: BondTerms,
    risk_free_rate: float,
    credit_spread: float = 0.0,
) -> float:
    """
    Macaulay duration: weighted-average time to cash flows.
    Provides intuition for interest-rate sensitivity of the bond floor.
    """
    y = risk_free_rate + credit_spread
    coupon = terms.coupon_payment()
    weighted_t = 0.0
    pv_total = 0.0
    for t in terms.coupon_dates():
        pv = coupon * math.exp(-y * t)
        weighted_t += t * pv
        pv_total += pv
    pv_principal = terms.face_value * math.exp(-y * terms.maturity)
    weighted_t += terms.maturity * pv_principal
    pv_total += pv_principal
    if pv_total <= 0:
        return float("nan")
    return weighted_t / pv_total


def cash_flows_for_tree(
    terms: BondTerms,
    times: List[float],
    eps: float = 1e-8,
) -> List[float]:
    """
    Map coupon payments to a discrete tree-time grid.

    For each tree time `t_i`, return the total coupon cash that falls in
    the interval (t_{i-1}, t_i]. Used by the binomial tree to add
    accrued coupons at each step.

    Parameters
    ----------
    terms : BondTerms
    times : list of tree times (length N+1, t_0 = 0, t_N = maturity)
    eps   : tolerance for boundary matching
    """
    coupon = terms.coupon_payment()
    cf = [0.0] * len(times)
    coupon_dates = terms.coupon_dates()
    j = 0  # pointer into times
    for cd in coupon_dates:
        # Advance pointer to the first tree time >= coupon date
        while j < len(times) and times[j] < cd - eps:
            j += 1
        if j < len(times):
            cf[j] += coupon
        else:
            cf[-1] += coupon
    return cf
