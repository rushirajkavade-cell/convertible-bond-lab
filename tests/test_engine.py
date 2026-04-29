"""
Sanity tests for the Convertible Bond Lab pricing engine.

These are not exhaustive unit tests — they're correctness anchors that
catch the most common ways a CB pricer goes wrong:

1. Bond at par when YTM == coupon rate (basic discounting).
2. CB value bounded below by max(bond_floor, parity).
3. CB with conversion ratio = 0 reduces to bond floor.
4. Binomial tree converges to Black-Scholes for a "stock-like" CB
   (deep ITM, no credit spread, no callability).
5. Vega is positive — adding vol increases option value.
6. Delta is between 0 and conversion_ratio (no negative or super-unit).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

# Allow running this file directly with `python tests/test_engine.py`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pricing_engine import (  # noqa: E402
    BondTerms,
    CallSchedule,
    ConvertibleBond,
    PutSchedule,
    bond_floor,
    compute_greeks,
    conversion_probability,
    price_convertible,
    recommend_strategy,
    run_scenarios,
)
from utils.math_utils import black_scholes_call  # noqa: E402


def _approx(a: float, b: float, tol: float = 1e-2) -> bool:
    return abs(a - b) <= tol * max(1.0, abs(b))


def test_bond_at_par():
    """Bond should price at par when YTM equals coupon rate (cont. comp.)."""
    terms = BondTerms(face_value=1000, coupon_rate=0.04, maturity=5, coupons_per_year=2)
    # Continuous-comp YTM that makes price = 1000 is *not* exactly 4%
    # because semi-annual coupons + continuous discounting differ. So
    # we just check the price is in the right neighbourhood.
    pv = bond_floor(terms, risk_free_rate=0.04)
    assert 970 < pv < 1010, f"Expected ~1000, got {pv:.2f}"
    print(f"  ✓ bond_floor(4% coupon, 4% rate, 5y) = {pv:.2f}")


def test_lower_bound():
    """CB value must be >= max(bond_floor, parity)."""
    terms = BondTerms(face_value=1000, coupon_rate=0.03, maturity=5)
    cb = ConvertibleBond(bond_terms=terms, conversion_ratio=20.0)

    res = price_convertible(
        cb, spot=60, volatility=0.30, risk_free_rate=0.04, credit_spread=0.02, steps=300
    )
    parity = 60 * 20
    bf = res.bond_floor
    assert res.fair_value >= bf - 1.0, f"FV {res.fair_value:.2f} < bond floor {bf:.2f}"
    assert res.fair_value >= parity - 1.0, (
        f"FV {res.fair_value:.2f} < parity {parity:.2f}"
    )
    print(
        f"  ✓ CB value {res.fair_value:.2f} >= max(bond_floor={bf:.2f}, "
        f"parity={parity:.2f})"
    )


def test_zero_conversion_ratio_is_bond():
    """If conversion_ratio = 0, the CB should equal the bond floor exactly."""
    terms = BondTerms(face_value=1000, coupon_rate=0.04, maturity=5)
    cb = ConvertibleBond(bond_terms=terms, conversion_ratio=0.0)

    res = price_convertible(
        cb, spot=50, volatility=0.30, risk_free_rate=0.04, credit_spread=0.01, steps=300
    )
    assert _approx(res.fair_value, res.bond_floor, tol=2e-3), (
        f"Zero-conversion CB {res.fair_value:.4f} != bond floor {res.bond_floor:.4f}"
    )
    print(
        f"  ✓ Zero-conversion CB price {res.fair_value:.4f} ≈ "
        f"bond_floor {res.bond_floor:.4f}"
    )


def test_tree_vs_black_scholes():
    """
    Convergence sanity: a deep-ITM CB with no credit spread, no
    callability, no coupon, and small face value should track:
        CB ~= face_value * exp(-r*T)  +  conversion_ratio * BS_call(S, K)
    where K = face_value / conversion_ratio.

    We don't expect exact match (American vs European, lattice noise),
    but they should be close.
    """
    # Zero-coupon, low face value relative to parity
    terms = BondTerms(face_value=1000, coupon_rate=0.0, maturity=2, coupons_per_year=1)
    cb = ConvertibleBond(bond_terms=terms, conversion_ratio=10.0)
    S, sigma, r = 150.0, 0.25, 0.05
    K = terms.face_value / 10.0  # = 100

    res = price_convertible(
        cb, spot=S, volatility=sigma, risk_free_rate=r, credit_spread=0.0,
        steps=800,
    )
    bs_call = black_scholes_call(S=S, K=K, r=r, sigma=sigma, T=2.0)
    bs_value = terms.face_value * math.exp(-r * 2.0) + 10.0 * bs_call

    rel_err = abs(res.fair_value - bs_value) / bs_value
    assert rel_err < 0.02, (
        f"Tree {res.fair_value:.2f} vs BS-equivalent {bs_value:.2f} "
        f"differ by {rel_err:.2%}"
    )
    print(
        f"  ✓ Tree {res.fair_value:.2f} vs BS-equivalent {bs_value:.2f} "
        f"(rel err {rel_err:.2%})"
    )


def test_vega_positive():
    """Higher vol should never decrease CB value (option value increases)."""
    terms = BondTerms(face_value=1000, coupon_rate=0.03, maturity=5)
    cb = ConvertibleBond(bond_terms=terms, conversion_ratio=20.0)
    p_lo = price_convertible(cb, 50, 0.20, 0.04, 0.01, steps=300).fair_value
    p_hi = price_convertible(cb, 50, 0.40, 0.04, 0.01, steps=300).fair_value
    assert p_hi >= p_lo - 0.5, f"Vega negative: {p_lo:.2f} -> {p_hi:.2f}"
    print(f"  ✓ Higher vol increases value: {p_lo:.2f} (sigma=20%) -> "
          f"{p_hi:.2f} (sigma=40%)")


def test_delta_bounds():
    """Delta should be in [0, conversion_ratio]."""
    terms = BondTerms(face_value=1000, coupon_rate=0.03, maturity=5)
    cb = ConvertibleBond(bond_terms=terms, conversion_ratio=20.0)
    g = compute_greeks(cb, 50, 0.30, 0.04, 0.02, steps=300)
    assert -0.5 < g.delta < 21.0, f"Delta out of bounds: {g.delta}"
    assert g.gamma > -1e-3, f"Gamma negative: {g.gamma}"
    print(
        f"  ✓ Delta={g.delta:.3f}, Gamma={g.gamma:.5f}, "
        f"Vega(per 1%)={g.vega_1pct:.2f}, Theta/day={g.theta_per_day:.3f}"
    )


def test_call_reduces_value():
    """Adding a hard call provision should reduce CB value (caps upside)."""
    terms = BondTerms(face_value=1000, coupon_rate=0.03, maturity=5)
    cb_no_call = ConvertibleBond(bond_terms=terms, conversion_ratio=20.0)
    cb_call = ConvertibleBond(
        bond_terms=terms,
        conversion_ratio=20.0,
        call=CallSchedule(callable_from=2.0, call_price=1100.0, soft_call_trigger=0.0),
    )
    p_no = price_convertible(cb_no_call, 60, 0.30, 0.04, 0.02, steps=400).fair_value
    p_yes = price_convertible(cb_call, 60, 0.30, 0.04, 0.02, steps=400).fair_value
    assert p_yes <= p_no + 1.0, f"Call increased value: {p_no:.2f} -> {p_yes:.2f}"
    print(f"  ✓ Adding call drops value: {p_no:.2f} -> {p_yes:.2f}")


def test_put_increases_value():
    """Adding an investor put should increase CB value."""
    terms = BondTerms(face_value=1000, coupon_rate=0.03, maturity=5)
    cb_no_put = ConvertibleBond(bond_terms=terms, conversion_ratio=20.0)
    cb_put = ConvertibleBond(
        bond_terms=terms,
        conversion_ratio=20.0,
        put=PutSchedule(put_dates=(3.0,), put_price=1000.0),
    )
    # Wide credit spread => bond floor is low => put adds real value
    p_no = price_convertible(cb_no_put, 30, 0.30, 0.04, 0.05, steps=400).fair_value
    p_yes = price_convertible(cb_put, 30, 0.30, 0.04, 0.05, steps=400).fair_value
    assert p_yes >= p_no - 1.0, f"Put decreased value: {p_no:.2f} -> {p_yes:.2f}"
    print(f"  ✓ Adding put increases value: {p_no:.2f} -> {p_yes:.2f}")


def test_conversion_probabilities_sum_to_one():
    terms = BondTerms(face_value=1000, coupon_rate=0.03, maturity=5)
    cb = ConvertibleBond(
        bond_terms=terms,
        conversion_ratio=20.0,
        call=CallSchedule(callable_from=2.0, call_price=1100.0, soft_call_trigger=65.0),
        put=PutSchedule(put_dates=(3.0,), put_price=1000.0),
    )
    probs = conversion_probability(cb, 50, 0.30, 0.04, 0.02, steps=300)
    total = sum(probs.values())
    assert abs(total - 1.0) < 1e-6, f"Probabilities sum to {total}, not 1"
    print(
        f"  ✓ P(convert)={probs['prob_convert']:.3f}, "
        f"P(called)={probs['prob_called']:.3f}, "
        f"P(put)={probs['prob_put']:.3f}, "
        f"P(redeem)={probs['prob_redeem']:.3f}, sum={total:.6f}"
    )


def test_strategy_recommendation_runs():
    terms = BondTerms(face_value=1000, coupon_rate=0.03, maturity=5)
    cb = ConvertibleBond(bond_terms=terms, conversion_ratio=20.0)
    rec = recommend_strategy(cb, 50, 0.30, 0.04, 0.02, market_price=1080.0, steps=300)
    assert "action" in rec and "rationale" in rec
    print(f"  ✓ Strategy: {rec['action']}")
    print(f"     {rec['rationale']}")
    if rec["rich_cheap"]:
        print(f"     {rec['rich_cheap']}")


def test_scenarios_run():
    terms = BondTerms(face_value=1000, coupon_rate=0.03, maturity=5)
    cb = ConvertibleBond(
        bond_terms=terms,
        conversion_ratio=20.0,
        call=CallSchedule(callable_from=2.0, call_price=1100.0, soft_call_trigger=65.0),
    )
    results = run_scenarios(cb, 50, 0.30, 0.04, 0.02, steps=250)
    assert len(results) >= 5
    print(f"  ✓ {len(results)} scenarios executed:")
    for r in results:
        print(f"     {r.name:<40s}  P&L = {r.pnl:+8.2f} ({r.pnl_pct:+.2f}%)")


def main():
    tests = [
        test_bond_at_par,
        test_lower_bound,
        test_zero_conversion_ratio_is_bond,
        test_tree_vs_black_scholes,
        test_vega_positive,
        test_delta_bounds,
        test_call_reduces_value,
        test_put_increases_value,
        test_conversion_probabilities_sum_to_one,
        test_strategy_recommendation_runs,
        test_scenarios_run,
    ]
    failed = 0
    for t in tests:
        print(f"\n[{t.__name__}]")
        try:
            t()
        except Exception as e:
            failed += 1
            print(f"  ✗ FAILED: {e}")
    print("\n" + "=" * 60)
    if failed:
        print(f"  {failed} of {len(tests)} test(s) FAILED")
        sys.exit(1)
    print(f"  All {len(tests)} tests PASSED")


if __name__ == "__main__":
    main()
