"""
Gemini client — key rotator 2D (key × model) + wrapper + high-level analyzer.

Semua interaksi dengan Gemini API lewat module ini. main.py tidak boleh
`import google.generativeai` langsung.
"""
from __future__ import annotations

import io
import json
import os
import re
import time

import google.generativeai as genai
import streamlit as st

from config.settings import PREFERRED_GEMINI_MODELS
from core.bandarmology import format_broker_list_for_ai
from prompts.stock_analysis import build_stock_analysis_prompt
from prompts.broksum_vision import BROKSUM_VISION_PROMPT
from prompts.mode_evaluation import evaluate_mode
from prompts.riwayat_analysis import build_riwayat_header, RIWAYAT_ANALYSIS_SUFFIX
from services.sheets_client import load_broksum_history

# ═══ TAMBAHKAN IMPORT INI ═══
# Sesuaikan nama fungsinya dengan yang ada di file database/sheets_client kamu
try:
    from services.sheets_client import load_foreign_flow_history
except ImportError:
    def load_foreign_flow_history(ticker, days=30):
        return None

# ═══════════════════════════════════════════════════════════════
# PIL / IMAGE SUPPORT
# ═══════════════════════════════════════════════════════════════
PIL_AVAILABLE = True
try:
    from PIL import Image
except ImportError:
    PIL_AVAILABLE = False


def compress_image_for_gemini(image, max_width=1280, max_height=960, quality=85):
    """Kompresi gambar untuk hemat token Gemini Vision."""
    if not PIL_AVAILABLE:
        return image

    img = None
    try:
        if isinstance(image, str):
            img = Image.open(image)
        elif hasattr(image, "read"):
            try:
                image.seek(0)
            except Exception:
                pass
            img = Image.open(image)
        else:
            img = image

        if img is None:
            return image

        img.thumbnail((max_width, max_height), Image.Resampling.LANCZOS)

        if img.mode in ("RGBA", "LA", "P"):
            rgb_img = Image.new("RGB", img.size, (255, 255, 255))
            try:
                if img.mode == "RGBA":
                    rgb_img.paste(img, mask=img.split()[-1])
                else:
                    rgb_img.paste(img)
            except Exception:
                rgb_img.paste(img.convert("RGB"))
            img = rgb_img

        compressed_io = io.BytesIO()
        img.save(compressed_io, format="JPEG", quality=quality, optimize=True)
        compressed_io.seek(0)
        return Image.open(compressed_io)
    except Exception as e:
        st.warning(f"⚠️ Kompresi gambar gagal: {e}. Menggunakan gambar original.")
        return image


# ═══════════════════════════════════════════════════════════════
# API KEY MANAGEMENT
# ═══════════════════════════════════════════════════════════════
def _load_gemini_keys() -> list[str]:
    """Baca semua Gemini API key dari st.secrets atau env var."""
    keys = []

    try:
        raw = st.secrets.get("GEMINI_API_KEYS", None)
        if isinstance(raw, list):
            keys = [str(k).strip() for k in raw if k]
        elif isinstance(raw, str):
            raw_s = raw.strip()
            if raw_s.startswith("["):
                try:
                    parsed = json.loads(raw_s)
                    keys = [str(k).strip() for k in parsed if k]
                except Exception:
                    keys = [k.strip() for k in raw_s.split(",") if k.strip()]
            else:
                keys = [k.strip() for k in raw_s.split(",") if k.strip()]
    except Exception:
        pass

    if not keys:
        try:
            single = st.secrets.get("GEMINI_API_KEY", "")
            if single:
                keys = [single]
        except Exception:
            pass
    if not keys:
        env = os.getenv("GEMINI_API_KEY", "")
        if env:
            keys = [env]

    seen, out = set(), []
    for k in keys:
        k = str(k).strip()
        if k and len(k) >= 20 and k not in seen:
            seen.add(k)
            out.append(k)
    return out


def get_gemini_api_key() -> str:
    """Ambil key pertama (untuk display)."""
    keys = _load_gemini_keys()
    return keys[0] if keys else ""


def _get_key_rotator_state() -> dict:
    """State rotator 2D: key × model, disimpan di session_state."""
    if "_gemini_rotator" not in st.session_state:
        st.session_state._gemini_rotator = {
            "keys": _load_gemini_keys(),
            "current_idx": 0,
            "cooldown_until": {},
            "cooldown_combos": {},
            "models_cache": {},
            "cache_time": {},
        }
    state = st.session_state._gemini_rotator
    state.setdefault("cooldown_combos", {})
    state.setdefault("models_cache", {})
    state.setdefault("cache_time", {})
    return state


def _get_models_for_key(key_idx: int) -> list[str]:
    """Daftar model yang support generateContent untuk key ini (cache 1 jam)."""
    state = _get_key_rotator_state()
    keys = state["keys"]
    if key_idx >= len(keys):
        return PREFERRED_GEMINI_MODELS

    now = time.time()
    cached_time = state["cache_time"].get(key_idx, 0)
    if now - cached_time < 3600 and key_idx in state["models_cache"]:
        return state["models_cache"][key_idx]

    try:
        genai.configure(api_key=keys[key_idx])
        models = [
            m.name.split("/")[-1]
            for m in genai.list_models()
            if "generateContent" in m.supported_generation_methods
        ]
        ordered = [m for m in PREFERRED_GEMINI_MODELS if m in models]
        ordered += [m for m in models if m not in ordered]
        state["models_cache"][key_idx] = ordered
        state["cache_time"][key_idx] = now
        return ordered
    except Exception:
        state["models_cache"][key_idx] = PREFERRED_GEMINI_MODELS
        state["cache_time"][key_idx] = now
        return PREFERRED_GEMINI_MODELS


def _find_next_combo():
    """Return (key_idx, model_name, key) yang tersedia, atau (None, None, None)."""
    state = _get_key_rotator_state()
    keys = state["keys"]
    if not keys:
        return None, None, None

    now = time.time()
    n_keys = len(keys)

    for key_offset in range(n_keys):
        key_idx = (state["current_idx"] + key_offset) % n_keys
        if now < state["cooldown_until"].get(key_idx, 0):
            continue
        models = _get_models_for_key(key_idx)
        for model_name in models:
            combo_key = f"{key_idx}:{model_name}"
            if now < state["cooldown_combos"].get(combo_key, 0):
                continue
            return key_idx, model_name, keys[key_idx]

    return None, None, None


def _mark_combo_exhausted(key_idx: int, model_name: str, cooldown_sec: int = 70):
    """Tandai combo (key, model) cooldown."""
    state = _get_key_rotator_state()
    state["cooldown_combos"][f"{key_idx}:{model_name}"] = time.time() + cooldown_sec
    models = _get_models_for_key(key_idx)
    now = time.time()
    if all(now < state["cooldown_combos"].get(f"{key_idx}:{m}", 0) for m in models):
        state["cooldown_until"][key_idx] = now + cooldown_sec
        state["current_idx"] = (key_idx + 1) % len(state["keys"])


def get_active_gemini_key() -> str | None:
    key_idx, _, key = _find_next_combo()
    if key:
        return key
    state = _get_key_rotator_state()
    return state["keys"][0] if state["keys"] else None


def mark_gemini_key_exhausted(cooldown_sec: int = 70):
    """Backward compat — tandai key aktif cooldown."""
    state = _get_key_rotator_state()
    if not state["keys"]:
        return
    idx = state["current_idx"]
    state["cooldown_until"][idx] = time.time() + cooldown_sec
    state["current_idx"] = (idx + 1) % len(state["keys"])


def is_gemini_quota_error(err) -> bool:
    """Deteksi error 429/quota dari Gemini."""
    s = str(err).lower()
    signals = [
        "429", "quota", "rate limit", "resource_exhausted",
        "resource has been exhausted", "too many requests",
        "exceeded your current quota", "quota exceeded",
    ]
    return any(sig in s for sig in signals)


def configure_gemini_with_active_key() -> bool:
    """Configure genai pakai key aktif."""
    key = get_active_gemini_key()
    if not key:
        return False
    try:
        genai.configure(api_key=key)
        return True
    except Exception:
        return False


# ═══════════════════════════════════════════════════════════════
# CALL WRAPPER — 2D ROTATION
# ═══════════════════════════════════════════════════════════════
def call_gemini_auto_rotate(prompt, image=None, generation_config=None, max_retries=None):
    """
    2D rotation wrapper — coba semua kombinasi (key × model) saat kena 429.

    Kuota efektif = jumlah_keys × jumlah_models × 1.500 RPD
    Contoh: 2 key × 8 model = ~24.000 RPD

    Order cek error (penting supaya cooldown tepat):
    1. 429 quota → parse retry_delay, rotate combo
    2. Image/format error → cooldown 300s, coba model lain
    3. Model invalid → cooldown 600s, coba model lain
    4. Transient 500/503 → retry dengan backoff
    5. Safety block → STOP (semua model akan block)
    6. Unknown → break
    """
    if max_retries is None:
        state = _get_key_rotator_state()
        n_keys = max(1, len(state["keys"]))
        n_models = len(PREFERRED_GEMINI_MODELS)
        # Harus cukup untuk semua combo (keys × models) + overhead sleep attempts
        max_retries = max(20, n_keys * n_models + n_keys + 4)

    last_err = None
    tried_combos = set()

    _image_errs = (
        "image dimensions", "image size", "image too large",
        "unsupported mime", "unsupported image", "invalid image",
        "failed to process image", "image format", "payload size",
        "request payload size exceeds", "invalid image data",
    )
    _model_invalid_errs = (
        "model not found", "model is not supported",
        "models/", "does not exist", "model does not exist",
        "no longer available",
    )
    _transient_errs = ("500", "503", "internal error", "overloaded", "temporarily")
    _safety_errs = ("safety", "blocked", "prohibited")

    for attempt in range(max_retries):
        key_idx, model_name, active_key = _find_next_combo()

        # ── Semua combo cooldown → tunggu sampai ada yang bebas ──
        if not active_key or not model_name:
            state = _get_key_rotator_state()
            if state["cooldown_combos"]:
                earliest = min(state["cooldown_combos"].values())
                wait = max(1, min(20, earliest - time.time() + 1))
            else:
                wait = 2
            time.sleep(wait)
            continue

        combo_id = (key_idx, model_name)
        if combo_id in tried_combos:
            # Sudah dicoba di call ini → cooldown pendek (5s), bukan 70s
            # supaya key/model lain bisa langsung dipilih tanpa nunggu 70s
            _mark_combo_exhausted(key_idx, model_name, cooldown_sec=5)
            continue
        tried_combos.add(combo_id)

        try:
            genai.configure(api_key=active_key)
            model = genai.GenerativeModel(model_name)

            content = [prompt, image] if image is not None else prompt

            if generation_config:
                response = model.generate_content(
                    content,
                    generation_config=generation_config,
                )
            else:
                response = model.generate_content(content)

            return response.text.strip(), None

        except Exception as e:
            err_str = str(e)
            err_lower = err_str.lower()
            last_err = err_str

            # ── 429 quota → parse retry_delay, lalu rotate combo ──
            if is_gemini_quota_error(e):
                cooldown_sec = 70  # default fallback
                m1 = re.search(r'retry in ([\d\.]+)s', err_lower)
                m2 = re.search(r'seconds:\s*(\d+)', err_lower)
                if m1:
                    cooldown_sec = max(10, int(float(m1.group(1))) + 5)
                elif m2:
                    cooldown_sec = max(10, int(m2.group(1)) + 5)
                _mark_combo_exhausted(key_idx, model_name, cooldown_sec=cooldown_sec)
                st.toast(
                    f"🔄 {model_name} @ key#{key_idx+1} limit ({cooldown_sec}s) → rotate",
                    icon="🔑",
                )
                time.sleep(0.3)
                continue

            # ═══ Cek #1: Image/format error → coba model lain ═══
            if any(x in err_lower for x in _image_errs):
                _mark_combo_exhausted(key_idx, model_name, cooldown_sec=300)
                st.toast(
                    f"⚠️ {model_name} tolak image → coba model lain",
                    icon="🖼️",
                )
                continue

            # ═══ Cek #2: Model invalid / tidak tersedia ═══
            if any(x in err_lower for x in _model_invalid_errs):
                _mark_combo_exhausted(key_idx, model_name, cooldown_sec=600)
                continue

            # ═══ Cek #3: Transient error (500/503) → retry dengan backoff ═══
            if any(x in err_lower for x in _transient_errs) and attempt < max_retries - 1:
                time.sleep(2 ** min(attempt, 3))
                continue

            # ═══ Cek #4: Safety block → semua model akan block → STOP ═══
            if any(x in err_lower for x in _safety_errs):
                return None, f"Gambar diblokir safety filter Gemini: {err_str[:120]}"

            # ═══ Cek #5: Error lain (unknown) → break ═══
            break

    state = _get_key_rotator_state()
    n_loaded = len(state.get("keys", []))
    return None, f"Gagal setelah percobaan limit (Total keys loaded: {n_loaded}). Error terakhir: {last_err}"


def dapatkan_model_gemini(api_key=None):
    """
    Return (model, error).
    Auto-rotate kalau key kena limit.

    FIX: Tidak lagi melakukan API test call — cukup resolve key & model via rotator.
    Ini menghemat quota + mempercepat response.
    """
    state = _get_key_rotator_state()
    # Backward compat: kalau rotator kosong tapi ada api_key manual
    if not state["keys"] and api_key:
        state["keys"] = [api_key]

    if not state["keys"]:
        return None, "API key belum diisi."

    key_idx, model_name, active_key = _find_next_combo()
    if not active_key or not model_name:
        return None, "Semua Gemini API key sedang cooldown."

    try:
        genai.configure(api_key=active_key)
        model = genai.GenerativeModel(model_name)
        return model, None
    except Exception as e:
        return None, f"Error membuat model: {str(e)}"


# ═══════════════════════════════════════════════════════════════
# UTILS
# ═══════════════════════════════════════════════════════════════
def bersihkan_teks_ai(teks: str) -> str:
    if not teks:
        return teks
    teks = re.sub(r"^#{1,3}\s*", "", teks, flags=re.MULTILINE)
    teks = re.sub(r"\*\*", "", teks)
    teks = re.sub(r"\*", "", teks)
    return teks.replace("\n", "<br>")

def _ringkas_riwayat(riwayat: list, ticker: str) -> str:
    """Ringkas riwayat jadi statistik agregat — hemat token, AI tetap dapat pola.
    Handles field 'Outcome' maupun 'Actual_Outcome' (fallback)."""
    if not riwayat:
        return "Belum ada riwayat."

    tick = (ticker or "").upper().strip()
    filtered = [r for r in riwayat if not tick or str(r.get("Saham", "")).upper().strip() == tick]
    if not filtered:
        return f"Belum ada riwayat untuk {tick or 'saham ini'}."

    recent = filtered[:30]

    def _outcome(r) -> str:
        return str(r.get("Actual_Outcome") or r.get("Outcome") or "").upper().strip()

    def _is_win(r):
        return _outcome(r) in ("TP", "PROFIT", "WIN", "HIT_TP")

    def _is_loss(r):
        return _outcome(r) in ("SL", "LOSS", "HIT_SL")

    def _rrr(r):
        try:
            return float(r.get("RRR", 0) or 0)
        except (TypeError, ValueError):
            return 0.0

    resolved = [r for r in recent if _is_win(r) or _is_loss(r)]
    n_res = len(resolved)
    wins = sum(1 for r in resolved if _is_win(r))

    lines = [
        f"Track record {tick or 'saham ini'} "
        f"({n_res} resolved dari {len(recent)} riwayat total):"
    ]

    if n_res == 0:
        lines.append("- Belum ada outcome resolved — perlakukan dengan ketidakpastian tinggi.")
        return "\n".join(lines)

    wr = wins / n_res * 100
    avg_rrr = sum(_rrr(r) for r in resolved) / n_res
    lines.append(f"- Win rate: {wr:.1f}% ({wins}W/{n_res - wins}L), Avg RRR: {avg_rrr:.2f}")

    # Breakdown per Mode (fallback Gaya)
    by_mode: dict[str, list] = {}
    for r in resolved:
        m = str(r.get("Mode") or r.get("Gaya") or "?")
        by_mode.setdefault(m, []).append(r)
    if len(by_mode) > 1:
        parts = [
            f"{m}: {len(items)}t WR {sum(1 for x in items if _is_win(x)) / len(items) * 100:.0f}%"
            for m, items in sorted(by_mode.items(), key=lambda kv: -len(kv[1]))
        ]
        lines.append(f"- Per mode: {' | '.join(parts)}")

    # Breakdown per rezim
    by_rezim: dict[str, list] = {}
    for r in resolved:
        rz = str(r.get("Rezim") or "?")
        by_rezim.setdefault(rz, []).append(r)
    if len(by_rezim) > 1:
        parts = [
            f"{rz}: {len(items)}t WR {sum(1 for x in items if _is_win(x)) / len(items) * 100:.0f}%"
            for rz, items in sorted(by_rezim.items(), key=lambda kv: -len(kv[1]))
        ]
        lines.append(f"- Per rezim: {' | '.join(parts)}")

    lines.append("- 3 trade terakhir:")
    for r in recent[:3]:
        o = _outcome(r) or "pending"
        miss = " (entry miss)" if str(r.get("Entry_Miss", "")).lower() in ("yes", "y", "true") else ""
        lines.append(
            f"  • {r.get('Waktu', '?')} {r.get('Sinyal', '?')} RRR {r.get('RRR', '?')} → {o}{miss}"
        )

    return "\n".join(lines)
def _ringkas_broksum_tren(history: list) -> str:
    """Ringkas broksum — detail top-3 broker hanya untuk snapshot TERBARU.
    Snapshot lama cukup summary untuk deteksi perubahan tren."""
    if not history:
        return ""

    history_sorted = sorted(history, key=lambda r: str(r.get("upload_date", "")), reverse=True)
    newest = history_sorted[0]

    buyers_raw = newest.get("top_buyers", "[]")
    sellers_raw = newest.get("top_sellers", "[]")
    buyers_list = json.loads(buyers_raw) if isinstance(buyers_raw, str) else (buyers_raw or [])
    sellers_list = json.loads(sellers_raw) if isinstance(sellers_raw, str) else (sellers_raw or [])

    buyers_text, buyers_sum = format_broker_list_for_ai(buyers_list[:3])
    sellers_text, sellers_sum = format_broker_list_for_ai(sellers_list[:3])

    lines = [
        f"**Bandarmology ({len(history_sorted)} snapshot, terbaru {newest.get('upload_date', '?')})**",
        f"Status: {newest.get('bandarmology_status', '?')}",
        f"Pembeli top-3 ({buyers_sum}):\n{buyers_text}",
        f"Penjual top-3 ({sellers_sum}):\n{sellers_text}",
        f"Summary: {str(newest.get('summary_narrative', ''))[:100]}",
    ]

    if len(history_sorted) > 1:
        oldest = history_sorted[-1]
        old_sum = str(oldest.get("summary_narrative", ""))[:100]
        lines.append(f"Snapshot lama ({oldest.get('upload_date', '?')}): {oldest.get('bandarmology_status', '?')}")
        if old_sum and old_sum != str(newest.get("summary_narrative", ""))[:100]:
            lines.append(f"  Summary: {old_sum}")
        lines.append("⚠️ Bandingkan 2 snapshot di atas untuk deteksi tren akumulasi/distribusi Bandar 🐋 vs Retail 🧑.")

    return "\n".join(lines)


def _ringkas_foreign_flow(f_df) -> str:
    """Agregasi foreign flow 5 hari — bukan dump baris demi baris."""
    if f_df is None or f_df.empty:
        return ""

    tail = f_df.tail(5)
    nets = [float(row.get("net_foreign", 0) or 0) for _, row in tail.iterrows()]
    if not nets:
        return ""

    total = sum(nets)
    hari_pos = sum(1 for n in nets if n > 0)

    def _fmt(n):
        if abs(n) >= 1e12: return f"{n/1e12:+.2f} T"
        if abs(n) >= 1e9: return f"{n/1e9:+.2f} M"
        if abs(n) >= 1e6: return f"{n/1e6:+.2f} Jt"
        return f"{n:+,.0f}"

    arah = "akumulasi" if total > 0 else "distribusi"
    if len(nets) >= 2:
        trend = "naik" if nets[-1] > nets[0] else ("turun" if nets[-1] < nets[0] else "flat")
    else:
        trend = "flat"

    return (
        f"**Foreign Flow 5 hari terakhir:**\n"
        f"- Total net: {_fmt(total)} ({arah} bersih)\n"
        f"- {hari_pos}/{len(nets)} hari net buy\n"
        f"- Tren: {trend}"
    )
# ═══════════════════════════════════════════════════════════════
# HIGH-LEVEL ANALYZERS
# ═══════════════════════════════════════════════════════════════
def analisis_saham_dengan_ai(data_saham, riwayat, api_key, ticker=None):
    """Analisis saham dengan Gemini AI. ticker optional → fetch broksum dari DB.
    
    Hemat token: riwayat diagregasi, broksum hanya snapshot terbaru top-3, 
    foreign flow diagregasi 5 hari.
    """
    ticker_clean = ticker or data_saham.get("Saham", "")

    # ── Riwayat (agregat, hemat ~94% token) ──
    riwayat_text = _ringkas_riwayat(riwayat, ticker_clean)

    # ── Broksum context (ringkas, hemat ~90% token) ──
    broksum_context = ""
    if ticker:
        try:
            from services.sheets_client import load_broksum_history
            history = load_broksum_history(ticker)
            if history:
                broksum_context = _ringkas_broksum_tren(history)
        except Exception:
            pass

    # ── Foreign flow (agregat, hemat ~80% token) ──
    foreign_flow_trend_text = ""
    if ticker:
        try:
            from services.sheets_client import load_foreign_flow_history
            f_df = load_foreign_flow_history(ticker, days=30)
            foreign_flow_trend_text = _ringkas_foreign_flow(f_df)
        except Exception as e:
            print(f"Gagal load foreign_flow_history di gemini_client: {e}")

    prompt = build_stock_analysis_prompt(
        data_saham, riwayat_text, broksum_context, foreign_flow_trend_text
    )

    response_text, err = call_gemini_auto_rotate(prompt)
    if err:
        return None, f"Gagal menghasilkan insight AI: {err}"
    return response_text, None
def _ringkas_riwayat_global(riwayat_data, riwayat_actual):
    """Agregasi riwayat global jadi statistik — hemat ~90% token vs raw dump.
    Key lookup mengikuti pola project: (Waktu, Saham, Mode) → (Waktu, Saham, Gaya) → (Waktu, Saham)."""
    if not riwayat_data:
        return "Belum ada riwayat."

    rows = []
    for r in riwayat_data[:30]:
        waktu = r.get("Waktu")
        saham = r.get("Saham")
        mode = r.get("Mode") or r.get("Gaya") or "SW"

        actual = (
            riwayat_actual.get((waktu, saham, mode))
            or riwayat_actual.get((waktu, saham, r.get("Gaya")))
            or riwayat_actual.get((waktu, saham))
            or {}
        )

        outcome = str(actual.get("Outcome") or actual.get("Actual_Outcome") or "").upper().strip()
        entry_miss = str(actual.get("Entry_Miss", "")).lower() in ("yes", "y", "true")

        rows.append({
            "mode": mode,
            "rezim": str(r.get("Rezim") or "?"),
            "sinyal": str(r.get("Sinyal") or "?"),
            "rrr": float(r.get("RRR") or 0),
            "sentimen": str(r.get("Sentimen") or "?"),
            "win": outcome in ("TP", "PROFIT", "WIN", "HIT_TP"),
            "loss": outcome in ("SL", "LOSS", "HIT_SL"),
            "entry_miss": entry_miss,
        })

    resolved = [r for r in rows if r["win"] or r["loss"]]
    n = len(resolved)
    if n == 0:
        return f"30 riwayat terakhir: 0 resolved (belum ada Outcome tercatat)."

    def breakdown(key):
        groups = {}
        for r in resolved:
            groups.setdefault(r[key], []).append(r)
        parts = [
            f"{k}: {len(items)}t WR {sum(1 for x in items if x['win']) / len(items) * 100:.0f}%"
            for k, items in sorted(groups.items(), key=lambda kv: -len(kv[1]))
        ]
        return " | ".join(parts)

    total_w = sum(1 for r in resolved if r["win"])
    avg_rrr = sum(r["rrr"] for r in resolved) / n
    entry_miss_count = sum(1 for r in resolved if r["entry_miss"])

    lines = [
        f"STATISTIK AGREGAT {n} trade resolved (dari {len(rows)} riwayat terakhir):",
        f"- Overall WR: {total_w / n * 100:.1f}% ({total_w}W/{n - total_w}L), avg RRR {avg_rrr:.2f}",
        f"- Entry miss: {entry_miss_count}/{n} ({entry_miss_count / n * 100:.0f}%)",
        f"- Per mode: {breakdown('mode')}",
        f"- Per rezim: {breakdown('rezim')}",
        f"- Per sinyal: {breakdown('sinyal')}",
        f"- Per sentimen: {breakdown('sentimen')}",
    ]

    if len(resolved) >= 20:
        last10, prev10 = resolved[:10], resolved[10:20]
        wr_last = sum(1 for x in last10 if x["win"]) / 10 * 100
        wr_prev = sum(1 for x in prev10 if x["win"]) / 10 * 100
        trend = "improving" if wr_last > wr_prev else ("declining" if wr_last < wr_prev else "stabil")
        lines.append(f"- Tren: 10 terakhir WR {wr_last:.0f}% vs 10 sebelumnya {wr_prev:.0f}% ({trend})")

    return "\n".join(lines)


def analisis_riwayat_global(riwayat_data, riwayat_actual, api_key):
    """Analisis riwayat global — input agregat, hemat ~90% token."""
    if not riwayat_data:
        return None, "Belum ada riwayat."

    agregat = _ringkas_riwayat_global(riwayat_data, riwayat_actual)
    prompt = build_riwayat_header() + agregat + "\n\n" + RIWAYAT_ANALYSIS_SUFFIX

    response_text, err = call_gemini_auto_rotate(prompt)
    if err:
        return None, err
    return response_text, None

def evaluasi_mode_dengan_ai(res_swing, res_day, ticker_raw, api_key=None):
    """Evaluasi mode Swing vs Day Trade — LOKAL, tanpa panggil Gemini (hemat token)."""
    try:
        data = evaluate_mode(res_swing, res_day, ticker_raw)
        return data, None
    except Exception as e:
        return None, f"evaluate_mode error: {e}"
# ═══════════════════════════════════════════════════════════════
# VISION — BROKSUM SCAN
# ═══════════════════════════════════════════════════════════════
def analisis_broksum_gemini_vision(image, api_key):
    """Scan Broksum pakai Gemini Vision (2D rotation)."""
    if not PIL_AVAILABLE:
        return None, "Library Pillow (PIL) belum terpasang."
    if not api_key:
        return None, "Gemini API Key belum diisi di sidebar."

    try:
        compressed_image = compress_image_for_gemini(
            image, max_width=1280, max_height=960, quality=85
        )

        response_text, err = call_gemini_auto_rotate(
            BROKSUM_VISION_PROMPT, image=compressed_image,
        )
        if err:
            return None, f"Error Gemini Vision: {err}"
        raw_text = response_text

        if "```json" in raw_text:
            raw_text = raw_text.split("```json")[1].split("```")[0].strip()
        elif "```" in raw_text:
            raw_text = raw_text.split("```")[1].split("```")[0].strip()

        try:
            parsed = json.loads(raw_text, strict=False)
            return parsed, None
        except Exception:
            match = re.search(r"\{.*\}", raw_text, re.DOTALL)
            if match:
                parsed = json.loads(match.group(0), strict=False)
                return parsed, None
            return {"summary_narrative": raw_text, "bandarmology_status": "Raw AI Response"}, None

    except Exception as e:
        return None, f"Error Gemini Vision: {str(e)}"


# ═══════════════════════════════════════════════════════════════
# NEWS SENTIMENT EXTRACTION (Poin 5b)
# ═══════════════════════════════════════════════════════════════
import concurrent.futures

_NEWS_SENTIMENT_PROMPT = """Kamu adalah analis saham IDX Indonesia. Analisis sentimen headline berita berikut.

{numbered}

Output JSON array SAJA (tanpa prose, tanpa markdown fence), {n} item sejajar urutan headline:
[
  {{"sentiment": <float -1.0..1.0>, "entities": [<list ticker/nama entitas>], "catalyst_type": "<dividend|earnings|regulation|macro|mna|litigation|other>", "confidence": <float 0.0..1.0>}},
  ...
]

Panduan sentiment:
- Katalis positif (dividen naik, laba melonjak, buyback, kontrak baru): +0.5 s/d +1.0
- Katalis negatif (suspensi, PKPU, gagal bayar, rugi, delisting): -0.5 s/d -1.0
- Netral / tidak jelas arah: -0.1 s/d +0.1
- Catalyst "other" kalau bukan salah satu kategori jelas di atas
"""


def _empty_sentiment(reason: str = "") -> dict:
    return {
        "sentiment": 0.0, "entities": [], "catalyst_type": "other",
        "confidence": 0.0, "_fallback": True, "_reason": reason,
    }


def _normalize_sentiment_obj(data: dict) -> dict:
    try:
        sentiment = max(-1.0, min(1.0, float(data.get("sentiment", 0.0))))
    except (ValueError, TypeError):
        sentiment = 0.0
    try:
        confidence = max(0.0, min(1.0, float(data.get("confidence", 0.5))))
    except (ValueError, TypeError):
        confidence = 0.5
    entities = data.get("entities") or []
    if not isinstance(entities, list):
        entities = []
    catalyst = str(data.get("catalyst_type", "other") or "other").lower().strip()
    valid = {"dividend", "earnings", "regulation", "macro",
             "mna", "litigation", "other"}
    if catalyst not in valid:
        catalyst = "other"
    return {
        "sentiment": sentiment,
        "entities": [str(e).strip() for e in entities if e][:10],
        "catalyst_type": catalyst,
        "confidence": confidence,
    }


def _strip_fences(text: str) -> str:
    text = text.strip()
    if "```json" in text:
        text = text.split("```json")[1].split("```")[0].strip()
    elif "```" in text:
        text = text.split("```")[1].split("```")[0].strip()
    return text


def _parse_sentiment_array(raw: str, expected_n: int) -> list[dict]:
    """Parse JSON array — 3 tier fallback (direct, extract, per-object)."""
    if not raw:
        return [_empty_sentiment("empty")] * expected_n
    text = _strip_fences(raw)

    # Tier 1: direct JSON array
    try:
        data = json.loads(text, strict=False)
        if isinstance(data, list):
            out = [_normalize_sentiment_obj(d) if isinstance(d, dict)
                   else _empty_sentiment("non_dict")
                   for d in data[:expected_n]]
            while len(out) < expected_n:
                out.append(_empty_sentiment("missing"))
            return out
    except Exception:
        pass

    # Tier 2: extract array via regex
    m = re.search(r"\[.*\]", text, re.DOTALL)
    if m:
        try:
            data = json.loads(m.group(0), strict=False)
            if isinstance(data, list):
                out = [_normalize_sentiment_obj(d) if isinstance(d, dict)
                       else _empty_sentiment("non_dict")
                       for d in data[:expected_n]]
                while len(out) < expected_n:
                    out.append(_empty_sentiment("missing"))
                return out
        except Exception:
            pass

    # Tier 3: extract individual objects
    objs = re.findall(r"\{[^{}]+\}", text)
    if objs:
        out = []
        for o in objs[:expected_n]:
            try:
                d = json.loads(o, strict=False)
                out.append(_normalize_sentiment_obj(d))
            except Exception:
                out.append(_empty_sentiment("obj_parse_fail"))
        while len(out) < expected_n:
            out.append(_empty_sentiment("missing"))
        return out

    return [_empty_sentiment("no_json")] * expected_n


def extract_news_sentiment_gemini(
    headlines: list[str],
    max_headlines: int = 3,
    max_retries: int = 2,
) -> list[dict]:
    """
    Structured extraction sentimen + entities + catalyst untuk batch headline.

    Return list[dict] sejajar headlines[:max_headlines]:
      {"sentiment": float, "entities": list[str],
       "catalyst_type": str, "confidence": float}

    Return [] kalau:
      - headlines kosong
      - tidak ada API key terkonfigurasi
      - Gemini gagal / rate-limited / timeout (caller harus fallback ke VADER)
    """
    import os
    if os.getenv("DISABLE_GEMINI_NEWS", "").lower() in ("1", "true", "yes"):
        return []

    if not headlines:
        return []

    if not _load_gemini_keys():
        return []  # early-exit sebelum sentuh rotator/session_state

    cleaned = []
    for h in headlines[:max_headlines]:
        if h and str(h).strip():
            cleaned.append(str(h).strip()[:300].replace("\n", " ").replace("\r", " "))
    if not cleaned:
        return []

    n = len(cleaned)
    numbered = "\n".join(f'{i+1}. "{h}"' for i, h in enumerate(cleaned))
    prompt = _NEWS_SENTIMENT_PROMPT.format(numbered=numbered, n=n)

    try:
        raw, err = call_gemini_auto_rotate(prompt, max_retries=max_retries)
    except Exception:
        return []

    if err or not raw:
        return []

    return _parse_sentiment_array(raw, expected_n=n)
