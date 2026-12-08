"""Unit tests for core.scanner — Wilder RSI & strict overbought guard."""
import numpy as np
import pandas as pd

from core.scanner import score_stock_tech


def _make_df(closes, volume_base=1_000_000):
    closes = np.asarray(closes, dtype=float)
    n = len(closes)
    return pd.DataFrame({
        "Open": closes * 0.995,
        "High": closes * 1.01,
        "Low": closes * 0.99,
        "Close": closes,
        "Volume": np.full(n, volume_base, dtype=float),
    })


def test_scanner_wilder_rsi_not_fooled_by_single_down_day():
    """Regresi: 13 hari naik kecil + 1 hari turun sedikit harus RSI tinggi (>70), bukan ~33."""
    base = np.linspace(1000, 1050, 60)
    # 13 hari naik +1%, 1 hari turun -0.5%
    tail = [base[-1]]
    for i in range(14):
        if i == 10:
            tail.append(tail[-1] * 0.995)
        else:
            tail.append(tail[-1] * 1.01)
    closes = np.concatenate([base, tail[1:]])
    df_stock = _make_df(closes)
    df_ihsg = _make_df(np.linspace(7000, 7050, len(closes)))

    res = score_stock_tech(df_stock, "TEST", df_ihsg)
    assert res is not None
    assert res["rsi"] > 70.0
    assert "BUY" not in res["signal"]


def test_scanner_overbought_stock_blocked_from_buy():
    """Saham yang rally terus-menerus (RSI > 70) tidak boleh lolos sebagai sinyal BUY."""
    base = np.full(60, 1000.0)
    rally = 1000.0 * (1.025 ** np.arange(1, 21))
    closes = np.concatenate([base, rally])
    df_stock = _make_df(closes, volume_base=2_000_000)
    df_ihsg = _make_df(np.linspace(7000, 7200, len(closes)))

    res = score_stock_tech(df_stock, "HOT", df_ihsg)
    assert res is not None
    assert res["rsi"] > 75.0
    assert "BUY" not in res["signal"]


def test_scanner_healthy_uptrend_still_passes():
    """Saham uptrend sehat (RSI < 70, outperform IHSG) tetap bisa mendapat sinyal BUY."""
    # Konsolidasi 65 hari di sekitar 1000, lalu naik bertahap dengan pullback kecil (RSI ~60)
    rng = np.random.default_rng(7)
    base_steps = rng.normal(loc=0.0, scale=0.01, size=65)
    tail_steps = [-0.010, -0.008, -0.012, -0.006, 0.008, 0.010, -0.005, 0.011, -0.004, 0.009, 0.010, -0.006, 0.011, 0.012, 0.010]
    steps = np.concatenate([base_steps, tail_steps])
    closes = 1000.0 * np.cumprod(1.0 + steps)
    df_stock = _make_df(closes, volume_base=1_500_000)
    df_stock.iloc[-5:, df_stock.columns.get_loc("Volume")] = 3_500_000
    df_ihsg = _make_df(np.linspace(7000, 7030, len(closes)))

    res = score_stock_tech(df_stock, "SEHAT", df_ihsg)
    assert res is not None
    assert 40.0 < res["rsi"] <= 70.0
    assert "BUY" in res["signal"]
