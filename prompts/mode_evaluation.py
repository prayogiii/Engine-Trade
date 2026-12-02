"""Evaluasi mode Swing vs Daytrade — versi LOKAL, tanpa panggil Gemini."""
from __future__ import annotations


def _score(res: dict) -> float:
    """Hitung skor komposit 0–100 dari RRR + Confidence + WinRate."""
    rrr = float(res.get('rrr') or 0)
    conf = float(res.get('confidence') or 0)          # 0-100
    win = float(res.get('win_bt') or 0) * 100         # 0-1 → 0-100

    # Normalisasi: RRR 3.0 = full, conf 80 = full, win 60% = full
    s_rrr = min(rrr / 3.0, 1.0) * 40
    s_conf = min(conf / 80.0, 1.0) * 35
    s_win = min(win / 60.0, 1.0) * 25
    return max(0.0, min(100.0, s_rrr + s_conf + s_win))


def evaluate_mode(res_swing: dict, res_day: dict, ticker_raw: str = "") -> dict:
    """
    Pengganti build_mode_evaluation_prompt — 100% lokal, tanpa token API.
    Return struktur sama persis dengan output JSON Gemini sebelumnya,
    jadi caller & UI tidak perlu diubah.
    """
    swing_score = _score(res_swing)
    day_score = _score(res_day)

    if day_score > swing_score + 5:          # buffer 5 poin biar gak flip-flop
        recommended = "Day Trade"
    elif swing_score > day_score + 5:
        recommended = "Swing Trade"
    else:
        recommended = "Swing Trade"          # default aman kalau seri

    return {
        "swing_score": round(swing_score, 1),
        "day_score": round(day_score, 1),
        "recommended_mode": recommended,
        "reasoning": (
            f"Skor lokal {ticker_raw or ''}: "
            f"Swing {swing_score:.0f} vs Day {day_score:.0f} "
            f"(bobot RRR 40% + Confidence 35% + WinRate 25%)."
        ).strip(),
    }


# Backward-compat: kalau ada kode lain yang masih import nama lama,
# arahkan otomatis ke versi lokal.
def build_mode_evaluation_prompt(res_swing: dict, res_day: dict, ticker_raw: str) -> str:
    raise RuntimeError(
        "build_mode_evaluation_prompt sudah dihapus (hemat token). "
        "Ganti pemanggilnya dengan evaluate_mode(res_swing, res_day, ticker_raw)."
    )
