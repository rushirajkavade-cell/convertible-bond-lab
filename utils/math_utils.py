"""
Math utilities for the Convertible Bond Lab.

Provides:
- Normal CDF (uses scipy if available, falls back to math.erf)
- Black-Scholes European call/put (used as a sanity check / benchmark)
- Year-fraction helpers
"""

from __future__ import annotations

import math

try:
    from scipy.stats import norm  # type: ignore
    _HAS_SCIPY = True
except ImportError:  # pragma: no cover
    _HAS_SCIPY = False


def norm_cdf(x: float) -> float:
    """Standard normal CDF Phi(x)."""
    if _HAS_SCIPY:
        return float(norm.cdf(x))
    # Abramowitz–Stegun via erf — accurate to ~1e-7
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def norm_pdf(x: float) -> float:
    """Standard normal PDF phi(x)."""
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def black_scholes_call(
    S: float, K: float, r: float, sigma: float, T: float, q: float = 0.0
) -> float:
    """
    Black-Scholes price of a European call on a stock paying continuous
    dividend yield q.

    Parameters
    ----------
    S : spot price
    K : strike
    r : risk-free rate (continuous compounding)
    sigma : volatility (annualised)
    T : time to expiry in years
    q : continuous dividend yield (default 0)
    """
    if T <= 0.0:
        return max(S - K, 0.0)
    if sigma <= 0.0:
        return max(S * math.exp(-q * T) - K * math.exp(-r * T), 0.0)

    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    return S * math.exp(-q * T) * norm_cdf(d1) - K * math.exp(-r * T) * norm_cdf(d2)


def black_scholes_put(
    S: float, K: float, r: float, sigma: float, T: float, q: float = 0.0
) -> float:
    """Black-Scholes price of a European put."""
    if T <= 0.0:
        return max(K - S, 0.0)
    if sigma <= 0.0:
        return max(K * math.exp(-r * T) - S * math.exp(-q * T), 0.0)

    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    return K * math.exp(-r * T) * norm_cdf(-d2) - S * math.exp(-q * T) * norm_cdf(-d1)
