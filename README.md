# Convertible Bond Laboratory

A production-grade convertible bond pricing and analysis platform:

- **Tsiveriotis–Fernandes (1998) binomial tree** for credit-aware pricing
- Bond floor with credit-spread adjustment
- Greeks (Delta, Gamma, Vega, Theta, Rho) via finite differences
- Risk-neutral conversion-probability analysis
- Optimal exercise tracking (Hold / Convert / Called / Put) at every node
- Scenario analysis (bull / bear / vol shock / credit shock / crisis)
- 2-D sensitivity heatmap over (spot × volatility)
- Interactive Streamlit dashboard

## Architecture

```
convertible_bond_lab/
├── pricing_engine/
│   ├── bond_pricer.py       # Bond floor, YTM, duration, coupon mapping
│   ├── binomial_tree.py     # Core CB pricer (TF split + American features)
│   ├── greeks.py            # Finite-difference Greeks
│   └── scenarios.py         # Scenario analysis & 2-D heatmap
├── utils/
│   └── math_utils.py        # Normal CDF, Black-Scholes (benchmark)
├── app/
│   └── streamlit_app.py     # Interactive dashboard
├── tests/
│   └── test_engine.py       # Sanity / convergence tests
├── requirements.txt
└── README.md
```

## Quick start

```bash
# 1. Create and activate a virtualenv
python3 -m venv .venv
source .venv/bin/activate          # on Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the test suite (should print "All N tests PASSED")
python tests/test_engine.py

# 4. Launch the dashboard
streamlit run app/streamlit_app.py
```

## Library-level usage

```python
from pricing_engine import (
    BondTerms, ConvertibleBond, CallSchedule, PutSchedule,
    price_convertible, compute_greeks,
    conversion_probability, recommend_strategy, run_scenarios,
)

terms = BondTerms(face_value=1000, coupon_rate=0.03, maturity=5,
                  coupons_per_year=2)
cb = ConvertibleBond(
    bond_terms=terms,
    conversion_ratio=20.0,                              # implied conv. price = 50
    call=CallSchedule(callable_from=2.0, call_price=1100, soft_call_trigger=65),
    put=PutSchedule(put_dates=(3.0,), put_price=1000),
)

result = price_convertible(
    cb, spot=50, volatility=0.30,
    risk_free_rate=0.04, credit_spread=0.02,
    steps=500,
)
print(f"Fair value: {result.fair_value:,.2f}")
print(f"Bond floor: {result.bond_floor:,.2f}")
print(f"Parity:     {result.parity:,.2f}")

g = compute_greeks(cb, spot=50, volatility=0.30,
                   risk_free_rate=0.04, credit_spread=0.02)
print(f"Delta = {g.delta:.3f}, Vega(1%) = {g.vega_1pct:.2f}")

probs = conversion_probability(cb, 50, 0.30, 0.04, 0.02)
print(probs)
```

## The model in two minutes

The Tsiveriotis–Fernandes split decomposes the convertible into:

- **Equity component E** (cash that arrives via conversion). Discounted
  at the risk-free rate `r`, because once converted there is no credit
  risk attached to those flows.
- **Bond component B** (cash that arrives via redemption / coupons / put).
  Discounted at the credit-adjusted rate `r + s`, because those flows
  depend on the issuer not defaulting.

At each node we hold `(E, B)` and back-induct:

```
E_cont = exp(-r·Δt)         · (p·E_up + (1-p)·E_down)
B_cont = exp(-(r+s)·Δt)     · (p·B_up + (1-p)·B_down) + coupon_at_step
V_cont = E_cont + B_cont
```

Then we apply (in order):

1. **Investor put** — investor takes `max(V_cont, put_price)`; cash is debt-like.
2. **Issuer call** — if `V > call_price` (and soft-call trigger is met),
   issuer calls; investor takes `max(call_price, parity)`. If the
   investor converts on call notice, the payoff is equity-like; if not,
   it's a debt-like cash redemption.
3. **Voluntary conversion** — if `parity > V`, convert; payoff is equity-like.

## Sanity tests covered

- Bond at par when coupon ≈ yield
- `CB value ≥ max(bond_floor, parity)` at every node
- Zero conversion-ratio reduces exactly to bond floor
- Tree converges to Black-Scholes for the equivalent stock-call case
- Vega is positive (more vol → more value)
- Delta lies in `[0, conversion_ratio]`
- Adding a call provision reduces value
- Adding a put provision increases value
- Risk-neutral outcome probabilities sum to 1
- Recommendation engine and scenario runner execute end-to-end

## Notes

- Default tree depth is 500 steps. Greeks use 400 steps. Scenarios use 300
  steps. These are all tunable from the sidebar.
- All rates / vols / spreads are continuous-compounding.
- Probabilities are **risk-neutral** — useful for relative pricing and
  hedging, not for predicting actual real-world outcome frequencies.

## References

Tsiveriotis, K. and Fernandes, C. (1998). *Valuing Convertible Bonds with
Credit Risk.* Journal of Fixed Income 8(2), 95–102.

Hull, J. (2018). *Options, Futures, and Other Derivatives* — Chapters 13
(Binomial trees), 14 (Wiener processes), 28 (Convertibles).
