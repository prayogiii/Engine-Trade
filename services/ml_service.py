"""
ML Service — orchestration & session caching untuk Global Cross-Emiten ML Model.
"""
from __future__ import annotations

import streamlit as st

from core.ml_model import train_and_evaluate_global_ml, predict_win_prob


def get_or_train_global_ml(
    riwayat: list[dict] | None = None,
    riwayat_actual: dict | None = None,
    force_retrain: bool = False,
) -> dict:
    """
    Ambil model ML global dari session_state cache, atau latih ulang jika
    jumlah data riwayat/actual berubah atau force_retrain=True.
    """
    if riwayat is None:
        riwayat = st.session_state.get("riwayat", []) or []
    if riwayat_actual is None:
        riwayat_actual = st.session_state.get("riwayat_actual", {}) or {}

    sig = (len(riwayat), len(riwayat_actual))
    cached = st.session_state.get("global_ml_bundle")
    if (
        not force_retrain
        and isinstance(cached, dict)
        and cached.get("_data_sig") == sig
    ):
        return cached

    bundle = train_and_evaluate_global_ml(riwayat, riwayat_actual)
    bundle["_data_sig"] = sig
    st.session_state["global_ml_bundle"] = bundle
    return bundle


def predict_live_win_prob(
    metrics: dict,
    riwayat: list[dict] | None = None,
    riwayat_actual: dict | None = None,
) -> dict:
    """Prediksi P(WIN) untuk analisis live secara aman (otomatis pilih SW/DT atau fallback Global)."""
    try:
        bundle = get_or_train_global_ml(riwayat=riwayat, riwayat_actual=riwayat_actual)
        if not bundle.get("ready"):
            return {
                "ml_active": False,
                "ml_win_prob": None,
                "ml_n_samples": bundle.get("n_evaluated", 0),
                "ml_model_scope": None,
            }
        return predict_win_prob(bundle, metrics)
    except Exception:
        return {"ml_active": False, "ml_win_prob": None, "ml_n_samples": 0, "ml_model_scope": None}
