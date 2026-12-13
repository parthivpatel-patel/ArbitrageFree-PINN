import math
import pytest
import quant_math


def test_cpp_black_scholes_pricing():
    engine = quant_math.AnalyticalPricingEngine()
    price = engine.black_scholes_call(100.0, 100.0, 1.0, 0.05, 0.2)
    assert price > 0.0
    assert abs(price - 10.45058) < 1e-3


def test_cpp_intrinsic_pricing():
    engine = quant_math.AnalyticalPricingEngine()
    price = engine.black_scholes_call(110.0, 100.0, 0.0, 0.05, 0.2)
    assert price == 10.0


def test_put_call_parity_and_greeks():
    engine = quant_math.AnalyticalPricingEngine()
    S, K, T, r, sigma = 105.0, 100.0, 0.75, 0.045, 0.25
    call_g = engine.black_scholes_greeks(S, K, T, r, sigma, True)
    put_g = engine.black_scholes_greeks(S, K, T, r, sigma, False)

    # Put-Call parity: C - P = S - K * exp(-rT)
    lhs = call_g.price - put_g.price
    rhs = S - K * math.exp(-r * T)
    assert abs(lhs - rhs) < 1e-8

    # Delta parity: Delta_C - Delta_P = 1
    assert abs((call_g.delta - put_g.delta) - 1.0) < 1e-8
    # Gamma and Vega identical for calls and puts
    assert abs(call_g.gamma - put_g.gamma) < 1e-8
    assert abs(call_g.vega - put_g.vega) < 1e-8


def test_implied_volatility_roundtrip():
    engine = quant_math.AnalyticalPricingEngine()
    for sigma in [0.10, 0.22, 0.45, 0.80]:
        p = engine.black_scholes_call(100.0, 95.0, 0.5, 0.05, sigma)
        iv = engine.implied_volatility(p, 100.0, 95.0, 0.5, 0.05, True)
        assert abs(iv - sigma) < 1e-6


def test_heston_and_sabr_and_arbitrage_audit():
    engine = quant_math.AnalyticalPricingEngine()
    # Heston with near-zero vol-of-vol approaches Black-Scholes
    bs = engine.black_scholes_call(100.0, 100.0, 1.0, 0.05, 0.2)
    hc = engine.heston_call(100.0, 100.0, 1.0, 0.05, 0.04, 2.0, 0.04, 0.01, 0.0)
    assert abs(hc - bs) < 0.05

    # SABR ATM vol positive
    sv = engine.sabr_implied_vol(100.0, 100.0, 1.0, 0.2, 1.0, -0.4, 0.3)
    assert 0.15 < sv < 0.30

    # Pure Black-Scholes grid must be 100% static-arbitrage free
    strikes = [80.0, 90.0, 100.0, 110.0, 120.0]
    maturities = [0.25, 0.5, 1.0, 2.0]
    grid = [
        [engine.black_scholes_call(100.0, k, t, 0.05, 0.22) for k in strikes]
        for t in maturities
    ]
    audit = engine.audit_surface_arbitrage(strikes, maturities, grid)
    assert audit.is_arbitrage_free is True
    assert audit.calendar_violations == 0
    assert audit.butterfly_violations == 0
    assert audit.monotonicity_violations == 0
