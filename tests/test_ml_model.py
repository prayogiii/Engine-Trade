"""Unit tests for core.ml_model — Global Cross-Emiten ML Trainer & Walk-Forward CV."""
import numpy as np

from core.ml_model import (
    build_ml_dataset,
    train_and_evaluate_global_ml,
    predict_win_prob,
)


def _make_synthetic_history(n=100):
    rng = np.random.default_rng(123)
    riwayat = []
    riwayat_actual = {}
    for i in range(n):
        waktu = f"2026-01-{(i // 4) + 1:02d} {(i % 4) + 9:02d}:00"
        saham = f"EM{i % 20:02d}"
        is_good = i % 2 == 0
        score = float(rng.normal(0.45 if is_good else -0.25, 0.15))
        rsi = float(rng.normal(55.0 if is_good else 74.0, 5.0))
        vol_s = float(rng.normal(80.0 if is_good else -20.0, 20.0))
        sent = float(rng.normal(0.35 if is_good else -0.20, 0.15))
        rrr = float(rng.uniform(1.8, 3.0) if is_good else rng.uniform(0.6, 1.2))
        prob_mc = 65.0 if is_good else 42.0

        riwayat.append({
            "Waktu": waktu,
            "Saham": saham,
            "Gaya": "SW",
            "Score": f"{score:.3f}",
            "RSI": f"{rsi:.1f}",
            "Vol_Surge": f"{vol_s:+.0f}%",
            "ZScore": "0.50" if is_good else "2.10",
            "Trend_Consistency": "80%" if is_good else "20%",
            "Beta": "1.10",
            "Momentum": "3.50%" if is_good else "-2.50%",
            "RRR": f"{rrr:.2f}",
            "Sentimen": f"{sent:.2f} (Positif)" if sent >= 0 else f"{sent:.2f} (Negatif)",
            "Prob Naik": f"{prob_mc:.1f}%",
            "Coppock": "Turning Up" if is_good else "Falling",
            "Rezim": "STABLE BULLISH" if is_good else "HIGH-STRESS PANIC",
        })
        riwayat_actual[(waktu, saham, "SW")] = {
            "Outcome": "WIN" if is_good else "LOSS",
        }
    return riwayat, riwayat_actual


def test_build_ml_dataset_filters_non_win_loss_and_sorts():
    riwayat = [
        {"Waktu": "2026-02-02 10:00", "Saham": "BBCA", "Gaya": "SW", "Score": "0.3", "RSI": "55", "Prob Naik": "60%"},
        {"Waktu": "2026-02-01 10:00", "Saham": "BBRI", "Gaya": "SW", "Score": "-0.2", "RSI": "72", "Prob Naik": "40%"},
        {"Waktu": "2026-02-03 10:00", "Saham": "TLKM", "Gaya": "SW", "Score": "0.1", "RSI": "50", "Prob Naik": "50%"},
    ]
    actual = {
        ("2026-02-02 10:00", "BBCA", "SW"): {"Outcome": "WIN"},
        ("2026-02-01 10:00", "BBRI", "SW"): {"Outcome": "LOSS"},
        ("2026-02-03 10:00", "TLKM", "SW"): {"Outcome": "NOT TOUCHED"},
    }
    X, y, ts = build_ml_dataset(riwayat, actual)
    assert len(y) == 2
    # Terurut kronologis: 2026-02-01 (LOSS=0) dulu, lalu 2026-02-02 (WIN=1)
    assert ts == ["2026-02-01 10:00", "2026-02-02 10:00"]
    assert list(y) == [0.0, 1.0]
    assert X.shape[0] == 2


def test_train_and_evaluate_global_ml_learns_pattern():
    riwayat, actual = _make_synthetic_history(100)
    bundle = train_and_evaluate_global_ml(riwayat, actual)

    assert bundle["ready"] is True
    assert bundle["n_evaluated"] == 100
    assert bundle["eval"]["ready"] is True
    assert bundle["eval"]["cv_accuracy"] > 0.75
    assert bundle["eval"]["cv_auc"] > 0.80
    assert len(bundle["feature_importance"]) > 0

    good_pred = predict_win_prob(bundle["model"], {
        "signal_score": 0.5, "rsi14": 54.0, "vol_surge_pct": 90.0,
        "zscore_val": 0.4, "trend_consistency": 80.0, "beta_ihsg": 1.1,
        "mom5d": 4.0, "rrr": 2.4, "avg_sentiment": 0.4, "prob_bull": 68.0,
        "coppock_status": "Turning Up", "is_daytrade": False, "regime": "STABLE BULLISH",
    })
    bad_pred = predict_win_prob(bundle["model"], {
        "signal_score": -0.3, "rsi14": 76.0, "vol_surge_pct": -30.0,
        "zscore_val": 2.3, "trend_consistency": 20.0, "beta_ihsg": 1.2,
        "mom5d": -3.0, "rrr": 0.8, "avg_sentiment": -0.3, "prob_bull": 38.0,
        "coppock_status": "Falling", "is_daytrade": False, "regime": "HIGH-STRESS PANIC",
    })
    assert good_pred["ml_active"] is True
    assert good_pred["ml_win_prob"] > bad_pred["ml_win_prob"]
    assert good_pred["ml_win_prob"] > 70.0
    assert bad_pred["ml_win_prob"] < 30.0


def test_insufficient_data_returns_not_ready():
    riwayat, actual = _make_synthetic_history(10)
    bundle = train_and_evaluate_global_ml(riwayat, actual)
    assert bundle["ready"] is False
    assert bundle["model"] is None


def test_mode_specific_sw_and_dt_routing_and_fallback():
    """SW dan DT punya model terpisah jika >=30 sampel, dan fallback ke Global jika <30."""
    riwayat_sw, actual_sw = _make_synthetic_history(60)
    # Tambahkan 15 sampel DT (<30) → DT harus fallback ke Global, SW harus ready
    riwayat_dt = []
    actual_dt = {}
    for i in range(15):
        waktu = f"2026-03-{(i % 20) + 1:02d} 10:00"
        saham = f"DT{i:02d}"
        is_win = i % 2 == 0
        riwayat_dt.append({
            "Waktu": waktu, "Saham": saham, "Gaya": "DT",
            "Score": "0.4" if is_win else "-0.3",
            "RSI": "58" if is_win else "75",
            "Vol_Surge": "+80%" if is_win else "-20%",
            "ZScore": "0.5", "Trend_Consistency": "80%", "Beta": "1.1",
            "Momentum": "3.0%" if is_win else "-2.0%",
            "RRR": "2.0" if is_win else "0.8",
            "Sentimen": "0.3", "Prob Naik": "65%" if is_win else "40%",
            "Coppock": "Rising", "Rezim": "STABLE BULLISH",
        })
        actual_dt[(waktu, saham, "DT")] = {"Outcome": "WIN" if is_win else "LOSS"}

    bundle = train_and_evaluate_global_ml(riwayat_sw + riwayat_dt, {**actual_sw, **actual_dt})
    assert bundle["ready"] is True
    assert bundle["modes"]["SW"]["ready"] is True
    assert bundle["modes"]["DT"]["ready"] is False

    base_metrics = {
        "signal_score": 0.4, "rsi14": 56.0, "vol_surge_pct": 80.0,
        "zscore_val": 0.4, "trend_consistency": 80.0, "beta_ihsg": 1.1,
        "mom5d": 3.0, "rrr": 2.2, "avg_sentiment": 0.3, "prob_bull": 65.0,
        "coppock_status": "Turning Up", "regime": "STABLE BULLISH",
    }
    pred_sw = predict_win_prob(bundle, {**base_metrics, "is_daytrade": False})
    pred_dt = predict_win_prob(bundle, {**base_metrics, "is_daytrade": True})
    assert pred_sw["ml_model_scope"] == "SW"
    assert pred_dt["ml_model_scope"] == "Global"
    assert pred_sw["ml_active"] is True
    assert pred_dt["ml_active"] is True
