"""
Global & Mode-Specific Cross-Emiten ML Model — pure NumPy/SciPy, tanpa Streamlit.

Melatih model Logistic Regression (L2-regularized) lintas seluruh riwayat
analisis yang sudah dievaluasi (WIN vs LOSS), dengan:
  - 19 fitur: 14 fitur dasar + 5 fitur non-linear (Zona RSI & Interaksi)
  - Model terpisah untuk Swing (SW) dan Daytrade (DT) + fallback Global
  - Walk-forward time-series cross-validation (no look-ahead bias)
  - Metrik out-of-sample: Accuracy, ROC-AUC, Brier Score, Learning Curve
  - Feature importance (koefisien terstandarisasi)
"""
from __future__ import annotations

import math
import re
from typing import Any

import numpy as np

try:
    from scipy.optimize import minimize as _scipy_minimize
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False


FEATURE_NAMES: tuple[str, ...] = (
    "score",
    "rsi",
    "vol_surge",
    "zscore",
    "trend_consistency",
    "beta",
    "momentum",
    "rrr",
    "sentiment",
    "prob_mc",
    "coppock_up",
    "is_daytrade",
    "regime_bullish",
    "regime_bearish_panic",
    # Non-linear zone & interaction features
    "rsi_oversold",
    "rsi_sweet_spot",
    "rsi_overbought",
    "score_x_bullish",
    "vol_x_mom",
)

FEATURE_LABELS_ID: dict[str, str] = {
    "score": "Skor V12",
    "rsi": "RSI-14",
    "vol_surge": "Volume Surge",
    "zscore": "Z-Score",
    "trend_consistency": "Konsistensi Tren",
    "beta": "Beta vs IHSG",
    "momentum": "Momentum 5H",
    "rrr": "Risk-Reward (RRR)",
    "sentiment": "Sentimen Berita",
    "prob_mc": "Prob Naik (MC)",
    "coppock_up": "Coppock Naik/Turning Up",
    "is_daytrade": "Mode Daytrade",
    "regime_bullish": "Regime Bullish",
    "regime_bearish_panic": "Regime Bearish/Panic",
    "rsi_oversold": "Zona RSI Oversold (<35)",
    "rsi_sweet_spot": "Zona RSI Sweet Spot (45-68)",
    "rsi_overbought": "Zona RSI Overbought (>72)",
    "score_x_bullish": "Interaksi Skor × Bullish",
    "vol_x_mom": "Interaksi Volume × Momentum",
}

MIN_SAMPLES_FOR_ML = 30


# ═══════════════════════════════════════════════════════════════
# PARSING & FEATURE EXTRACTION
# ═══════════════════════════════════════════════════════════════
def _parse_num(val: Any, default: float = float("nan")) -> float:
    """Parse angka dari string berformat koma/persen/Rp secara aman."""
    if val is None or isinstance(val, bool):
        return default
    if isinstance(val, (int, float)):
        f = float(val)
        return default if (math.isnan(f) or math.isinf(f)) else f
    s = str(val).strip()
    if not s or s.upper() in ("N/A", "NONE", "NULL", "-"):
        return default
    m = re.search(r"[-+]?\d[\d,]*\.?\d*", s)
    if not m:
        return default
    num_str = m.group(0).replace(",", "")
    try:
        f = float(num_str)
        return default if (math.isnan(f) or math.isinf(f)) else f
    except ValueError:
        return default


def _norm_gaya(val: Any) -> str:
    v = str(val or "").strip().lower()
    if v in ("dt", "daytrade", "day trade"):
        return "DT"
    if v in ("sw", "swing"):
        return "SW"
    return str(val or "").strip().upper()


def _lookup_actual(riwayat_actual: dict, waktu: str, saham: str, gaya: str) -> dict | None:
    """Cari record actual yang cocok di riwayat_actual."""
    if not riwayat_actual:
        return None
    g_norm = _norm_gaya(gaya)
    mode_long = "swing" if g_norm == "SW" else ("daytrade" if g_norm == "DT" else g_norm)
    for key in (
        (waktu, saham, g_norm),
        (waktu, saham, mode_long),
        (waktu, saham, gaya),
        (waktu, saham),
    ):
        if key in riwayat_actual:
            return riwayat_actual[key]
    return None


def _build_feature_vector(
    score: float,
    rsi_raw: float,
    vol_surge: float,
    zscore: float,
    trend_cons: float,
    beta: float,
    mom: float,
    rrr: float,
    sent: float,
    prob_mc: float,
    coppock_up: float,
    is_daytrade: float,
    regime_bullish: float,
    regime_bearish: float,
) -> np.ndarray:
    """Bangun vektor 19 fitur dari nilai dasar yang sudah dinormalisasi."""
    rsi_norm = (rsi_raw - 50.0) / 25.0 if not math.isnan(rsi_raw) else float("nan")
    rsi_oversold = (1.0 if rsi_raw < 35.0 else 0.0) if not math.isnan(rsi_raw) else 0.0
    rsi_sweet_spot = (1.0 if 45.0 <= rsi_raw <= 68.0 else 0.0) if not math.isnan(rsi_raw) else 0.0
    rsi_overbought = (1.0 if rsi_raw > 72.0 else 0.0) if not math.isnan(rsi_raw) else 0.0
    score_x_bullish = score * regime_bullish if not math.isnan(score) else float("nan")
    vol_x_mom = vol_surge * mom if (not math.isnan(vol_surge) and not math.isnan(mom)) else float("nan")

    return np.array([
        score, rsi_norm, vol_surge, zscore, trend_cons,
        beta, mom, rrr, sent, prob_mc,
        coppock_up, is_daytrade, regime_bullish, regime_bearish,
        rsi_oversold, rsi_sweet_spot, rsi_overbought,
        score_x_bullish, vol_x_mom,
    ], dtype=float)


def extract_features_from_row(row: dict) -> np.ndarray:
    """Ekstrak vektor fitur numerik dari 1 baris riwayat."""
    score = _parse_num(row.get("Score"))
    rsi_raw = _parse_num(row.get("RSI"))

    vol_surge = _parse_num(row.get("Vol_Surge"))
    if not math.isnan(vol_surge):
        vol_surge = float(np.clip(vol_surge / 100.0, -1.0, 3.0))

    zscore = _parse_num(row.get("ZScore"))
    if not math.isnan(zscore):
        zscore = float(np.clip(zscore, -4.0, 4.0))

    trend_cons = _parse_num(row.get("Trend_Consistency"))
    if not math.isnan(trend_cons):
        trend_cons = float(np.clip(trend_cons / 100.0, 0.0, 1.0))

    beta = _parse_num(row.get("Beta"))
    if not math.isnan(beta):
        beta = float(np.clip(beta, -2.0, 3.0))

    mom = _parse_num(row.get("Momentum"))
    if not math.isnan(mom):
        mom = float(np.clip(mom / 10.0, -2.0, 2.0))

    rrr = _parse_num(row.get("RRR"))
    if not math.isnan(rrr):
        rrr = float(np.clip(rrr, 0.0, 5.0))

    sent = _parse_num(row.get("Sentimen"))
    if not math.isnan(sent):
        sent = float(np.clip(sent, -1.0, 1.0))

    prob_mc = _parse_num(row.get("Prob Naik"))
    if not math.isnan(prob_mc):
        prob_mc = float(np.clip(prob_mc / 100.0, 0.0, 1.0))

    copp_str = str(row.get("Coppock", "") or "").lower()
    coppock_up = 1.0 if ("turning up" in copp_str or "rising" in copp_str) else 0.0

    gaya = _norm_gaya(row.get("Gaya", "SW"))
    is_daytrade = 1.0 if gaya == "DT" else 0.0

    rezim = str(row.get("Rezim", "") or "").upper()
    regime_bullish = 1.0 if ("BULLISH" in rezim or "UPTREND" in rezim) else 0.0
    regime_bearish = 1.0 if ("BEARISH" in rezim or "PANIC" in rezim) else 0.0

    return _build_feature_vector(
        score, rsi_raw, vol_surge, zscore, trend_cons,
        beta, mom, rrr, sent, prob_mc,
        coppock_up, is_daytrade, regime_bullish, regime_bearish,
    )


def extract_features_from_live(metrics: dict) -> np.ndarray:
    """Ekstrak vektor fitur dari output metrik live analysis."""
    rsi_raw = float(metrics.get("rsi14", 50.0))
    vol_surge_pct = float(metrics.get("vol_surge_pct", 0.0))
    zscore = float(metrics.get("zscore_val", 0.0))
    trend_cons = float(metrics.get("trend_consistency", 50.0))
    beta = float(metrics.get("beta_ihsg", 1.0))
    mom = float(metrics.get("mom5d", 0.0))
    rrr = float(metrics.get("rrr", 1.0))
    sent = float(metrics.get("avg_sentiment", 0.0))
    prob_mc = float(metrics.get("prob_bull", 50.0))
    copp_str = str(metrics.get("coppock_status", "") or "").lower()
    is_dt = 1.0 if metrics.get("is_daytrade", False) else 0.0
    rezim = str(metrics.get("regime", "") or "").upper()

    return _build_feature_vector(
        float(metrics.get("signal_score", 0.0)),
        rsi_raw,
        float(np.clip(vol_surge_pct / 100.0, -1.0, 3.0)),
        float(np.clip(zscore, -4.0, 4.0)),
        float(np.clip(trend_cons / 100.0, 0.0, 1.0)),
        float(np.clip(beta, -2.0, 3.0)),
        float(np.clip(mom / 10.0, -2.0, 2.0)),
        float(np.clip(rrr, 0.0, 5.0)),
        float(np.clip(sent, -1.0, 1.0)),
        float(np.clip(prob_mc / 100.0, 0.0, 1.0)),
        1.0 if ("turning up" in copp_str or "rising" in copp_str) else 0.0,
        is_dt,
        1.0 if ("BULLISH" in rezim or "UPTREND" in rezim) else 0.0,
        1.0 if ("BEARISH" in rezim or "PANIC" in rezim) else 0.0,
    )


def build_ml_dataset(
    riwayat: list[dict],
    riwayat_actual: dict,
    mode_filter: str | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Bangun dataset (X, y, timestamps) terurut kronologis dari riwayat + riwayat_actual.
    Hanya mengambil sampel yang sudah terevaluasi WIN (1) atau LOSS (0).
    mode_filter: None (semua), "SW" (Swing), atau "DT" (Daytrade).
    """
    target_mode = _norm_gaya(mode_filter) if mode_filter else None
    records = []
    for row in riwayat or []:
        waktu = str(row.get("Waktu", "") or "").strip()
        saham = str(row.get("Saham", "") or "").strip()
        gaya = _norm_gaya(row.get("Gaya", "SW") or "SW")
        if not waktu or not saham:
            continue
        if target_mode and gaya != target_mode:
            continue

        act = _lookup_actual(riwayat_actual, waktu, saham, gaya)
        if not act:
            continue
        outcome = str(act.get("Outcome", "") or "").strip().upper()
        if outcome == "WIN":
            y = 1.0
        elif outcome == "LOSS":
            y = 0.0
        else:
            continue

        feats = extract_features_from_row(row)
        records.append((waktu, feats, y))

    records.sort(key=lambda r: r[0])
    if not records:
        return np.empty((0, len(FEATURE_NAMES)), dtype=float), np.empty((0,), dtype=float), []

    X = np.vstack([r[1] for r in records])
    y = np.array([r[2] for r in records], dtype=float)
    timestamps = [r[0] for r in records]
    return X, y, timestamps


# ═══════════════════════════════════════════════════════════════
# IMPUTATION, SCALING & L2 LOGISTIC REGRESSION
# ═══════════════════════════════════════════════════════════════
def _sigmoid(z: np.ndarray) -> np.ndarray:
    z_clip = np.clip(z, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z_clip))


def _fit_preprocessor(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Hitung median, mean, std hanya dari data training."""
    medians = np.nanmedian(X, axis=0)
    medians = np.where(np.isnan(medians), 0.0, medians)
    X_imp = np.where(np.isnan(X), medians, X)
    means = np.mean(X_imp, axis=0)
    stds = np.std(X_imp, axis=0)
    stds = np.where(stds < 1e-6, 1.0, stds)
    return medians, means, stds


def _transform(X: np.ndarray, medians: np.ndarray, means: np.ndarray, stds: np.ndarray) -> np.ndarray:
    X_imp = np.where(np.isnan(X), medians, X)
    return (X_imp - means) / stds


def fit_logistic_l2(X: np.ndarray, y: np.ndarray, l2_reg: float = 2.0) -> dict:
    """
    Latih Logistic Regression dengan L2 regularization pada data X, y.
    Return model dict serializable (JSON-safe).
    """
    medians, means, stds = _fit_preprocessor(X)
    Xs = _transform(X, medians, means, stds)
    n, d = Xs.shape

    def _loss_and_grad(params):
        w = params[:-1]
        b = params[-1]
        logits = Xs @ w + b
        p = _sigmoid(logits)
        eps = 1e-12
        loss = -np.mean(y * np.log(p + eps) + (1.0 - y) * np.log(1.0 - p + eps))
        loss += 0.5 * (l2_reg / max(n, 1)) * float(np.sum(w * w))
        diff = (p - y) / max(n, 1)
        grad_w = Xs.T @ diff + (l2_reg / max(n, 1)) * w
        grad_b = float(np.sum(diff))
        return float(loss), np.append(grad_w, grad_b)

    init_params = np.zeros(d + 1, dtype=float)
    if SCIPY_AVAILABLE:
        res = _scipy_minimize(_loss_and_grad, init_params, jac=True, method="L-BFGS-B")
        params = res.x
    else:
        params = init_params.copy()
        lr = 0.2
        for _ in range(400):
            _, grad = _loss_and_grad(params)
            params -= lr * grad

    return {
        "weights": params[:-1].tolist(),
        "bias": float(params[-1]),
        "medians": medians.tolist(),
        "means": means.tolist(),
        "stds": stds.tolist(),
        "n_samples": int(n),
        "win_rate": float(np.mean(y)),
        "l2_reg": float(l2_reg),
    }


def predict_proba_from_array(model: dict, X: np.ndarray) -> np.ndarray:
    """Prediksi P(WIN) untuk matriks fitur X."""
    w = np.asarray(model["weights"], dtype=float)
    b = float(model["bias"])
    medians = np.asarray(model["medians"], dtype=float)
    means = np.asarray(model["means"], dtype=float)
    stds = np.asarray(model["stds"], dtype=float)
    Xs = _transform(X, medians, means, stds)
    return _sigmoid(Xs @ w + b)


def predict_win_prob(model_or_bundle: dict | None, metrics: dict) -> dict:
    """
    Prediksi P(WIN) dari metrik live analysis.
    Menerima model dict tunggal ATAU bundle penuh (otomatis pilih SW/DT jika ready,
    lalu fallback ke Global).
    """
    if not model_or_bundle:
        return {"ml_active": False, "ml_win_prob": None, "ml_n_samples": 0, "ml_model_scope": None}

    is_dt = bool(metrics.get("is_daytrade", False))
    target_mode = "DT" if is_dt else "SW"

    selected_model = None
    selected_scope = None
    selected_cv_acc = None

    if "modes" in model_or_bundle or "eval" in model_or_bundle:
        modes = model_or_bundle.get("modes", {})
        mode_entry = modes.get(target_mode, {})
        if mode_entry.get("ready") and mode_entry.get("model"):
            selected_model = mode_entry["model"]
            selected_scope = target_mode
            selected_cv_acc = mode_entry.get("eval", {}).get("cv_accuracy")
        elif model_or_bundle.get("ready") and model_or_bundle.get("model"):
            selected_model = model_or_bundle["model"]
            selected_scope = "Global"
            selected_cv_acc = model_or_bundle.get("eval", {}).get("cv_accuracy")
    elif model_or_bundle.get("weights"):
        selected_model = model_or_bundle
        selected_scope = "Global"

    if not selected_model or not selected_model.get("weights"):
        return {"ml_active": False, "ml_win_prob": None, "ml_n_samples": 0, "ml_model_scope": None}

    feats = extract_features_from_live(metrics).reshape(1, -1)
    prob = float(predict_proba_from_array(selected_model, feats)[0])
    return {
        "ml_active": True,
        "ml_win_prob": prob * 100.0,
        "ml_n_samples": int(selected_model.get("n_samples", 0)),
        "ml_model_scope": selected_scope,
        "ml_cv_accuracy": selected_cv_acc,
    }


# ═══════════════════════════════════════════════════════════════
# WALK-FORWARD EVALUATION & ROC-AUC
# ═══════════════════════════════════════════════════════════════
def compute_roc_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Hitung ROC-AUC via Mann-Whitney U (tanpa sklearn)."""
    pos = y_prob[y_true == 1]
    neg = y_prob[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    auc = (np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (len(pos) * len(neg))
    return float(auc)


def evaluate_walk_forward(
    X: np.ndarray,
    y: np.ndarray,
    n_folds: int = 5,
    min_train: int = MIN_SAMPLES_FOR_ML,
    l2_reg: float = 2.0,
) -> dict:
    """Walk-forward expanding-window cross-validation (no look-ahead bias)."""
    n = len(y)
    if n < min_train + 5:
        return {
            "ready": False,
            "n_samples": int(n),
            "cv_accuracy": None,
            "cv_auc": None,
            "cv_brier": None,
            "baseline_accuracy": float(max(np.mean(y), 1.0 - np.mean(y))) if n > 0 else 0.5,
            "learning_curve": [],
        }

    test_total = n - min_train
    fold_size = max(5, test_total // n_folds)
    oof_y = []
    oof_p = []
    learning_curve = []

    start_idx = min_train
    while start_idx < n:
        end_idx = min(n, start_idx + fold_size)
        X_tr, y_tr = X[:start_idx], y[:start_idx]
        X_te, y_te = X[start_idx:end_idx], y[start_idx:end_idx]

        if len(np.unique(y_tr)) < 2:
            start_idx = end_idx
            continue

        m = fit_logistic_l2(X_tr, y_tr, l2_reg=l2_reg)
        p_te = predict_proba_from_array(m, X_te)
        fold_acc = float(np.mean((p_te >= 0.5) == (y_te >= 0.5)))
        learning_curve.append({"n_train": int(start_idx), "accuracy": fold_acc})

        oof_y.append(y_te)
        oof_p.append(p_te)
        start_idx = end_idx

    if not oof_y:
        return {
            "ready": False,
            "n_samples": int(n),
            "cv_accuracy": None,
            "cv_auc": None,
            "cv_brier": None,
            "baseline_accuracy": float(max(np.mean(y), 1.0 - np.mean(y))),
            "learning_curve": [],
        }

    y_all = np.concatenate(oof_y)
    p_all = np.concatenate(oof_p)
    cv_acc = float(np.mean((p_all >= 0.5) == (y_all >= 0.5)))
    cv_brier = float(np.mean((p_all - y_all) ** 2))
    cv_auc = compute_roc_auc(y_all, p_all)
    baseline_acc = float(max(np.mean(y_all), 1.0 - np.mean(y_all)))

    return {
        "ready": True,
        "n_samples": int(n),
        "n_oof": int(len(y_all)),
        "cv_accuracy": cv_acc,
        "cv_auc": cv_auc,
        "cv_brier": cv_brier,
        "baseline_accuracy": baseline_acc,
        "learning_curve": learning_curve,
    }


def _train_single_scope(
    riwayat: list[dict],
    riwayat_actual: dict,
    mode_filter: str | None = None,
    l2_reg: float = 2.0,
) -> dict:
    """Latih & evaluasi satu scope (Global, SW, atau DT)."""
    X, y, _ = build_ml_dataset(riwayat, riwayat_actual, mode_filter=mode_filter)
    n_eval = len(y)
    n_win = int(np.sum(y == 1.0)) if n_eval else 0
    n_loss = int(np.sum(y == 0.0)) if n_eval else 0

    if n_eval < MIN_SAMPLES_FOR_ML or len(np.unique(y)) < 2:
        return {
            "ready": False,
            "n_evaluated": n_eval,
            "n_win": n_win,
            "n_loss": n_loss,
            "model": None,
            "eval": {"ready": False, "n_samples": n_eval},
            "feature_importance": [],
        }

    eval_res = evaluate_walk_forward(X, y, n_folds=5, min_train=MIN_SAMPLES_FOR_ML, l2_reg=l2_reg)
    final_model = fit_logistic_l2(X, y, l2_reg=l2_reg)

    fi = [
        {
            "feature": name,
            "label": FEATURE_LABELS_ID.get(name, name),
            "coef": float(coef),
            "abs_coef": abs(float(coef)),
        }
        for name, coef in zip(FEATURE_NAMES, final_model["weights"])
    ]
    fi.sort(key=lambda x: x["abs_coef"], reverse=True)

    return {
        "ready": True,
        "n_evaluated": n_eval,
        "n_win": n_win,
        "n_loss": n_loss,
        "model": final_model,
        "eval": eval_res,
        "feature_importance": fi,
    }


def train_and_evaluate_global_ml(
    riwayat: list[dict],
    riwayat_actual: dict,
    l2_reg: float = 2.0,
) -> dict:
    """
    Pipeline lengkap: latih model Global + sub-model terpisah SW (Swing) & DT (Daytrade).
    """
    n_total = len(riwayat or [])
    global_res = _train_single_scope(riwayat, riwayat_actual, mode_filter=None, l2_reg=l2_reg)
    sw_res = _train_single_scope(riwayat, riwayat_actual, mode_filter="SW", l2_reg=l2_reg)
    dt_res = _train_single_scope(riwayat, riwayat_actual, mode_filter="DT", l2_reg=l2_reg)

    return {
        **global_res,
        "n_total_riwayat": n_total,
        "modes": {
            "SW": sw_res,
            "DT": dt_res,
        },
    }
