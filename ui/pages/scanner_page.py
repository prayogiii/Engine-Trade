"""Scanner page — scan saham IDX + render hasil."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import streamlit as st

from services.yfinance_client import get_daftar_saham, load_ihsg_data, load_stock_data
from services.gemini_client import dapatkan_model_gemini
from services.news_client import get_headlines_for_ticker
from core.scanner import score_stock_tech
from core.riwayat import dapatkan_dict_swing_aktif


# ═══════════════════════════════════════════════════════════════
# PUBLIC API
# ═══════════════════════════════════════════════════════════════
def render_scanner_page(scan_btn: bool, mode_scan: str, likuiditas_min: int, ai_rerank: bool, max_price=10000):
    """Render scanner — execute scan + render hasil."""
    if scan_btn:
        _execute_scan(mode_scan, likuiditas_min, max_price)

    if st.session_state.get('scan_results'):
        _render_scan_results(mode_scan, likuiditas_min, ai_rerank, max_price)


# ═══════════════════════════════════════════════════════════════
# EXECUTE SCAN
# ═══════════════════════════════════════════════════════════════
def _execute_scan(mode_scan: str, likuiditas_min: int, max_price: int):
    st.title("🔍 Scanner Saham IDX (V12 Tech Score)")
    _max_p = st.session_state.get('_sb_max_price', 10000)
    st.write(f"Mode: {mode_scan} | Likuiditas Min: Rp {likuiditas_min:,.0f}/hari | Maks Harga: Rp {max_price:,.0f}")

    with st.spinner("📡 Mengambil daftar saham..."):
        daftar_saham = get_daftar_saham(mode_scan)
        st.info(f"📋 {len(daftar_saham)} saham akan dipindai.")

    ihsg_data = load_ihsg_data(period="6mo", interval="1d")
    if ihsg_data.empty:
        st.error("❌ Gagal mengambil data IHSG. Pastikan koneksi internet stabil.")
        st.stop()

    if "cancel_scan" not in st.session_state:
        st.session_state.cancel_scan = False

    cancel_col, _ = st.columns([1, 5])
    with cancel_col:
        if st.button("⏹️ Batalkan Scan"):
            st.session_state.cancel_scan = True

    progress_bar = st.progress(0)
    status_text = st.empty()
    hasil_scan = []

    def process_ticker(ticker):
        try:
            ticker_jk = f"{ticker}.JK"
            df = load_stock_data(ticker_jk, period="6mo", interval="1d")
            if df.empty or len(df) < 65:
                return None
            if 'Volume' in df.columns and len(df) >= 20:
                avg_vol = df['Volume'].rolling(20).mean().iloc[-1]
                last_price = float(df['Close'].iloc[-1])
                if avg_vol * last_price < likuiditas_min:
                    return None
            return score_stock_tech(df, ticker, ihsg_data, max_price=max_price)
        except Exception:
            return None

    total = len(daftar_saham)
    max_workers = 4

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_ticker = {executor.submit(process_ticker, t): t for t in daftar_saham}
        completed = 0
        for future in as_completed(future_to_ticker):
            if st.session_state.cancel_scan:
                executor.shutdown(wait=False, cancel_futures=True)
                break
            res = future.result()
            if res is not None:
                hasil_scan.append(res)
            completed += 1
            progress_bar.progress(completed / total)
            status_text.text(f"Memindai {future_to_ticker[future]} ({completed}/{total})...")

    if st.session_state.cancel_scan:
        st.warning("Scan dibatalkan oleh pengguna.")
        st.stop()

    progress_bar.empty()
    status_text.empty()

    if not hasil_scan:
        st.warning("Tidak ada saham yang lolos filter likuiditas atau data tidak lengkap.")
        st.stop()

    hasil_scan.sort(key=lambda x: x['techScore'], reverse=True)
    # Filter ketat: wajib sinyal BUY (bukan NEUTRAL/OVERBOUGHT), RSI <= 70, dan RRR >= 1.0
    buy_signals = [
        r for r in hasil_scan
        if "BUY" in r.get('signal', '')
        and r.get('rsi', 50.0) <= 70.0
        and r.get('rrr', 0.0) >= 1.0
    ]
    sell_signals = [r for r in hasil_scan if "SELL" in r.get('signal', '') or r['techScore'] < -0.20]
    top_buys = buy_signals[:10]
    top_sells = sorted(sell_signals, key=lambda x: x['techScore'])[:10]

    # Snapshot kondisi IHSG saat scan dijalankan
    _i_closes = ihsg_data['Close'].values
    _iT = len(_i_closes) - 1
    _i_ema20 = pd.Series(_i_closes).ewm(span=20, adjust=False).mean().iloc[-1]
    _i_sma20 = float(np.mean(_i_closes[-20:])) if len(_i_closes) >= 20 else float(_i_closes[-1])
    _i_ret5  = float((_i_closes[_iT] - _i_closes[_iT-5])  / _i_closes[_iT-5])  if _iT >= 5  else 0.0
    _i_ret20 = float((_i_closes[_iT] - _i_closes[_iT-20]) / _i_closes[_iT-20]) if _iT >= 20 else 0.0
    _risk_on = _i_ema20 > _i_sma20 and _i_ret5 > 0
    if not _risk_on and _i_ret5 < -0.03:
        _ihsg_regime = "Market Panic 🚨"
    elif _risk_on and _i_ret5 > 0.02:
        _ihsg_regime = "Market Bullish 📈"
    elif _risk_on:
        _ihsg_regime = "Market Sideways ➡️"
    else:
        _ihsg_regime = "Market Bearish 🔻"

    st.session_state.scan_results = {
        'buy_signals': buy_signals,
        'sell_signals': sell_signals,
        'top_buys': top_buys,
        'top_sells': top_sells,
        'total': total,
        'hasil_scan_count': len(hasil_scan),
        'daftar_saham_count': len(daftar_saham),
        'ihsg_regime': _ihsg_regime,
        'ihsg_ret5': _i_ret5,
        'ihsg_ret20': _i_ret20,
    }
    st.rerun()


# ═══════════════════════════════════════════════════════════════
# RENDER RESULTS
# ═══════════════════════════════════════════════════════════════
def _render_scan_results(mode_scan: str, likuiditas_min: int, ai_rerank: bool, max_price: int):
    sr = st.session_state.scan_results
    buy_signals = sr['buy_signals']
    sell_signals = sr['sell_signals']
    top_buys = sr['top_buys']
    top_sells = sr['top_sells']
    total = sr['total']
    hasil_scan_count = sr['hasil_scan_count']
    daftar_saham_count = sr['daftar_saham_count']

    dict_active_swings = dapatkan_dict_swing_aktif(
        st.session_state.get('riwayat', []),
        st.session_state.get('riwayat_actual', {}),
    )
    if st.session_state.get('hide_active_swings', False):
        buy_signals = [r for r in buy_signals if r['ticker'].replace(".JK", "").strip().upper() not in dict_active_swings]
        top_buys = [r for r in top_buys if r['ticker'].replace(".JK", "").strip().upper() not in dict_active_swings]

    st.title("🔍 Scanner Saham IDX (V12 Tech Score)")
    st.write(f"Mode: {mode_scan} | Likuiditas Min: Rp {likuiditas_min:,.0f}/hari")
    st.markdown(f"✅ **Berhasil scan:** {hasil_scan_count}/{daftar_saham_count} saham")
    st.markdown(f"📈 Kandidat Beli: {len(buy_signals)} | 📉 Kandidat Jual: {len(sell_signals)}")

    # Banner kondisi IHSG saat scan dilakukan
    ihsg_regime = sr.get('ihsg_regime', '')
    ihsg_ret5   = sr.get('ihsg_ret5', 0.0)
    ihsg_ret20  = sr.get('ihsg_ret20', 0.0)
    if ihsg_regime:
        _sign5  = f"+{ihsg_ret5*100:.2f}%"  if ihsg_ret5  >= 0 else f"{ihsg_ret5*100:.2f}%"
        _sign20 = f"+{ihsg_ret20*100:.2f}%" if ihsg_ret20 >= 0 else f"{ihsg_ret20*100:.2f}%"
        if "Panic" in ihsg_regime:
            st.error(f"🚨 **Kondisi Market Saat Scan: {ihsg_regime}** | IHSG 5H: {_sign5} | 20H: {_sign20}  \n"
                     f"Scanner memprioritaskan saham yang naik **lawan arus** IHSG. Hati-hati konfirmasi manual.")
        elif "Bearish" in ihsg_regime:
            st.warning(f"🔻 **Kondisi Market Saat Scan: {ihsg_regime}** | IHSG 5H: {_sign5} | 20H: {_sign20}  \n"
                       f"Saham dengan 🔥 RS Outperform Kuat = yang tahan banting / naik lawan arus — prioritaskan mereka.")
        elif "Bullish" in ihsg_regime:
            st.success(f"📈 **Kondisi Market Saat Scan: {ihsg_regime}** | IHSG 5H: {_sign5} | 20H: {_sign20}")
        else:
            st.info(f"➡️ **Kondisi Market Saat Scan: {ihsg_regime}** | IHSG 5H: {_sign5} | 20H: {_sign20}")

    col_buy, col_sell = st.columns([3, 1])
    with col_buy:
        st.subheader(f"🏆 TOP {len(top_buys)} RELATIF TERKUAT - Beli")
    with col_sell:
        st.subheader(f"🔻 TOP {len(top_sells)} RELATIF TERLEMAH - Jual")

    # ═══ AI RE-RANK ═══
    if ai_rerank and st.session_state.get("gemini_api_key"):
        with st.spinner("🤖 AI memverifikasi 15 kandidat (1 panggilan batch)..."):
            candidates = buy_signals[:15]
            if not candidates:
                st.info("Tidak ada kandidat Beli untuk diverifikasi AI.")
            else:
                headlines_map = {}
                for r in candidates:
                    headlines_map[r['ticker']] = get_headlines_for_ticker(r['ticker'])

                prompt = (
                    "Berikut hasil scan teknikal 15 saham. Verifikasi sinyal BUY dengan sentimen berita TERBARU yang saya berikan untuk setiap saham. "
                    "KELUARKAN HANYA JSON array, TANPA teks pembuka, analisis, atau catatan apapun. "
                    "Format: [{\"ticker\": \"BBRI\", \"confirm\": true, \"confidence_boost\": 0.0-0.15, \"reason\": \"singkat berdasarkan berita\"}]\n\n"
                )
                for r in candidates:
                    tick = r['ticker']
                    headlines = headlines_map.get(tick, ["(tidak ada berita)"])
                    prompt += (
                        f"{tick} | Signal: {r['signal']} | Tech Score: {r['techScore']:.3f} | "
                        f"Coppock: {r['coppockLabel']} | Est Return: {r['muEst']*100:.2f}% | "
                        f"Vol Surge: {r['volSurge']*100:.0f}% | RSI: {r['rsi']:.1f} | "
                        f"Z-Score: {r['zScore']:.2f} | Regime: {r['regime']} | "
                        f"Berita: {'; '.join(headlines)}\n"
                    )

                model, err = dapatkan_model_gemini(st.session_state.gemini_api_key)
                if model and not err:
                    try:
                        response = model.generate_content(prompt)
                        raw = response.text.strip()

                        start_idx = raw.rfind('[')
                        ai_data = []
                        if start_idx != -1:
                            json_str = raw[start_idx:].strip()
                            if json_str.startswith("```json"):
                                json_str = json_str[7:]
                            if json_str.endswith("```"):
                                json_str = json_str[:-3]
                            try:
                                import json
                                ai_data = json.loads(json_str)
                            except Exception:
                                st.error("Gagal parse JSON dari akhir respons.")
                        else:
                            st.error("Tidak ditemukan array JSON dalam respons AI.")

                        ai_confirmed = 0
                        ai_upgraded = 0
                        for item in ai_data:
                            ticker = item.get("ticker", "").upper()
                            for r in candidates:
                                if r['ticker'] == ticker:
                                    r['ai_confirm'] = item.get('confirm', False)
                                    r['ai_reason'] = item.get('reason', '')
                                    boost = item.get('confidence_boost', 0.0)
                                    r['ai_boost'] = boost
                                    r['hybrid_score'] = r['techScore'] + boost
                                    if r['ai_confirm']:
                                        ai_confirmed += 1
                                        if boost > 0.01:
                                            ai_upgraded += 1
                                    break

                        msg = f"🤖 AI Re‑Rank selesai: **{ai_confirmed}** saham dikonfirmasi"
                        if ai_upgraded > 0:
                            msg += f", **{ai_upgraded}** naik peringkat karena AI"
                        st.success(msg)

                        if candidates:
                            for r in candidates:
                                if 'hybrid_score' not in r:
                                    r['hybrid_score'] = r['techScore']
                            buy_signals.sort(key=lambda x: x.get('hybrid_score', x['techScore']), reverse=True)
                            top_buys = buy_signals[:10]
                            st.session_state.scan_results['buy_signals'] = buy_signals
                            st.session_state.scan_results['top_buys'] = top_buys

                        # ═══ EXPANDER DETAIL AI RE-RANK (restore dari monolith) ═══
                        with st.expander("📋 Lihat Detail AI Re‑Rank", expanded=False):
                            ai_table = []
                            for r in candidates:
                                if r.get('ai_confirm') is not None:
                                    ai_table.append({
                                        "Ticker": r['ticker'],
                                        "Tech Score": f"{r['techScore']:.3f}",
                                        "Hybrid Score": f"{r.get('hybrid_score', r['techScore']):.3f}",
                                        "AI Boost": f"{r.get('ai_boost', 0):.3f}",
                                        "AI Confirm": "✅" if r.get('ai_confirm') else "❌",
                                        "Reason": r.get('ai_reason', '')
                                    })
                            if ai_table:
                                df_ai = pd.DataFrame(ai_table)
                                df_ai.index = range(1, len(df_ai) + 1)
                                st.dataframe(df_ai, use_container_width=True)
                    except Exception as e:
                        st.error(f"Gagal memproses respons AI: {e}")
                else:
                    st.error("Gagal mengakses Gemini untuk AI Re‑Rank.")
    elif ai_rerank:
        st.info("Isi API Key Gemini di sidebar untuk mengaktifkan AI Re‑Rank.")

    # ═══ KARTU BUY ═══
    for idx, r in enumerate(top_buys):
        rank = idx + 1
        tick_clean = r['ticker'].replace(".JK", "").strip().upper()
        active_info = dict_active_swings.get(tick_clean)

        with st.container():
            col1, col2 = st.columns([3, 1])
            with col1:
                badge = ["🥇", "🥈", "🥉"][idx] if idx < 3 else f"#{rank}"
                stype = r.get('setupType')
                if not stype:
                    # Fallback untuk hasil scan yang masih tersimpan di memory session
                    if (r.get('rsNorm', 0) >= 0.20 or r.get('rsScore', 0) > 0.015) and r.get('rsi', 50) >= 45:
                        stype = "🔥 Strong Leader"
                    elif (r.get('zScore', 0) <= -1.0 and r.get('rsi', 50) <= 42) or r.get('rsi', 50) <= 32:
                        stype = "🎯 Oversold Rebound"
                    elif r.get('rsNorm', 0) >= 0.10:
                        stype = "🔥 Strong Leader"
                    else:
                        stype = "⚡ Trend Follower"
                setup_badge = f" &nbsp; `{stype}`"
                title_text = f"### {badge} {r['ticker']}  —  **{r['signal']}**{setup_badge}"
                if active_info:
                    title_text += f" &nbsp; ⏳ `[SWING AKTIF - Hari ke-{active_info['b_days']}]`"
                st.markdown(title_text)
                with col2:
                    st.metric("Harga", f"Rp {r['lastPrice']:,.0f}")

                    # ═══ Tampilkan AI Cross-check kalau sudah dijalankan ═══
                    ai_results = st.session_state.get('ai_crosscheck_buy', [])
                    ai_match = next((item for item in ai_results
                                    if item.get("ticker", "").upper() == tick_clean), None)
                    if ai_match:
                        sent_score = ai_match.get("sentiment_score", 0.0)
                        sent_label = f"+{sent_score:.2f}" if sent_score >= 0 else f"{sent_score:.2f}"
                        status = "☑️ Sejalan" if sent_score > 0 else "⛔ Berlawanan"
                        note = ai_match.get("note", "")
                        st.markdown(
                            f"**AI Sentimen: {sent_label}**<br/>{status}<br/>"
                            f"📰 <small>_{note}_</small>",
                            unsafe_allow_html=True
                        )

            if active_info:
                st.caption(f"⏳ **Swing Aktif dari {active_info['waktu']}** (Hari bursa ke-{active_info['b_days']})")

            bar_len = int(abs(r['techScore']) * 10)
            bar_str = "█" * bar_len + "░" * (10 - bar_len)
            score_text = f"Tech Score: **{r['techScore']:.3f}**  {bar_str}"
            if r.get('ai_confirm'):
                score_text += f"  |  Hybrid: **{r.get('hybrid_score', r['techScore']):.3f}**"
            st.caption(score_text)

            with st.expander("🔎 Detail Indikator"):
                ca, cb, cc = st.columns(3)
                ca.metric("Coppock", r['coppockLabel'])
                cb.metric("Est. Return", f"{r['muEst']*100:.2f}%")
                cc.metric("Regime", r['regime'])
                ca.metric("Confidence", f"{r['confidence']*100:.0f}%")
                cb.metric("Risk‑Adj (RRR)", f"{r['rrr']:.2f}")
                cc.metric("Likuiditas", r['likuiditas'])
                ca.metric("Est. TP Besok", f"Rp {r['tpEst']:,.0f}")
                cb.metric("Est. SL Besok", f"Rp {r['slEst']:,.0f}")
                cc.metric("Zona Entry", f"Rp {r['entryLow']:,.0f}-{r['entryHigh']:,.0f}")
                ca.metric("RSI-14", f"{r['rsi']:.1f}")
                cb.metric("Volume Surge", f"{r['volSurge']*100:.0f}%")
                cc.metric("Z‑Score", f"{r['zScore']:.2f}σ")
                # RS vs IHSG & Setup Type
                rs_raw = r.get('rsScore', 0.0)
                rs_lbl = r.get('rsLabel', '➖ N/A')
                ca.metric("RS vs IHSG (5D)", f"{rs_raw*100:+.2f}%", help="Outperformance saham vs IHSG 5 hari. Positif = naik lebih dari IHSG atau turun lebih sedikit.")
                cb.metric("RS Label", rs_lbl)
                cc.metric("Tipe Setup", stype)

                if stype == "🎯 Oversold Rebound":
                    st.info("🎯 **Oversold Rebound Play** — Saham diskon ekstrem yang mulai memantul (reversal trigger aktif). Tangkap peluang buy on weakness saat crash.")
                elif rs_raw > 0.02 and r.get('regime', '') in ("Market Bearish 🔻", "Market Panic 🚨"):
                    st.success("🔥 **Lawan Arus (Strong Leader)** — Saham naik / tahan banting saat IHSG bearish. Potensi genuine strength!")
                elif rs_raw < -0.02 and r.get('regime', '') in ("Market Bullish 📈",):
                    st.warning("⚠️ **Underperform** — Saham ini ketinggalan saat IHSG naik. Waspadai kelemahan tersembunyi.")
                if r.get('isCoppockTurningUp'):
                    st.info("⚡ **Coppock Turning Up** — Sinyal akumulasi terkuat!")
            st.divider()

    # ═══ KARTU SELL ═══
    if top_sells:
        for idx, r in enumerate(top_sells):
            rank = idx + 1
            tick_clean = r['ticker'].replace(".JK", "").strip().upper()

            col1, col2 = st.columns([3, 1])
            with col1:
                st.markdown(f"#{rank} **{r['ticker']}** — {r['signal']}")
                st.caption(
                    f"Tech Score: {r['techScore']:.3f} | "
                    f"Est Return: {r['muEst']*100:.2f}% | "
                    f"Regime: {r['regime']}"
                )
            with col2:
                st.metric("Harga", f"Rp {r['lastPrice']:,.0f}")

                # ▼ TAMBAHKAN INI — render AI cross-check untuk SELL
                ai_results = st.session_state.get('ai_crosscheck_sell', [])
                ai_match = next(
                    (item for item in ai_results
                     if item.get("ticker", "").upper() == tick_clean),
                    None
                )
                if ai_match:
                    sent_score = ai_match.get("sentiment_score", 0.0)
                    sent_label = f"+{sent_score:.2f}" if sent_score >= 0 else f"{sent_score:.2f}"
                    # untuk SELL: sentimen NEGATIF = sejalan
                    status = "☑️ Sejalan" if sent_score < 0 else "⛔ Berlawanan"
                    note = ai_match.get("note", "")
                    st.markdown(
                        f"**AI Sentimen: {sent_label}**<br/>{status}<br/>"
                        f"📰 <small>_{note}_</small>",
                        unsafe_allow_html=True
                    )
            st.divider()
    else:
        st.caption("(Tidak ada kandidat Jual yang memenuhi threshold)")
    # ═══════════════════════════════════════════════════════════════
    # PERKUAT CROSS-CHECK DENGAN AI SENTIMENT (OPSIONAL)
    # ═══════════════════════════════════════════════════════════════
    if buy_signals:
        st.markdown("---")
        reinforce_col, _ = st.columns([1, 3])
        with reinforce_col:
            if st.button("🛡️ Perkuat Cross-Check dgn Sentimen AI (tambahan)",
                         key="reinforce_ai"):
                if not st.session_state.get("gemini_api_key"):
                    st.error("API Key Gemini diperlukan.")
                else:
                    _run_ai_crosscheck(sr, mode_scan)


def _run_ai_crosscheck(sr, mode_scan):
    """Jalankan AI Cross-Check untuk top BUY & SELL."""
    import json
    from services.gemini_client import call_gemini_auto_rotate
    from services.news_client import get_headlines_for_ticker

    with st.spinner("🧠 Mengambil berita terbaru & menganalisis sentimen..."):
        candidates = sr.get('top_buys', [])
        top_sell_candidates = sr.get('top_sells', [])

        if not candidates and not top_sell_candidates:
            st.warning("Tidak ada kandidat untuk dianalisis.")
            return

        # ── Build prompt untuk BUY ──
        headlines_map = {}
        for r in candidates:
            headlines_map[r['ticker']] = get_headlines_for_ticker(r['ticker'])

        prompt = (
            "Berikut hasil scan teknikal 15 saham. Verifikasi sinyal BUY dengan sentimen berita TERBARU. "
            "KELUARKAN HANYA JSON array, TANPA teks lain. "
            'Format: [{"ticker": "BBRI", "sentiment_score": 0.0 (skala -1..1), "note": "singkat berdasarkan berita"}]\n\n'
        )
        for r in candidates:
            tick = r['ticker']
            headlines = headlines_map.get(tick, ["(tidak ada berita)"])
            prompt += f"{tick} | Tech Score: {r['techScore']:.3f} | Est Return: {r['muEst']*100:.2f}% | Berita: {'; '.join(headlines)}\n"

        raw, err = call_gemini_auto_rotate(prompt)
        sentiments = []
        if raw and not err:
            try:
                start_idx = raw.rfind('[')
                if start_idx != -1:
                    json_str = raw[start_idx:].strip()
                    if json_str.startswith("```json"):
                        json_str = json_str[7:]
                    if json_str.endswith("```"):
                        json_str = json_str[:-3]
                    sentiments = json.loads(json_str)
            except Exception as e:
                st.error(f"Gagal parse JSON dari AI: {e}")
        else:
            st.error(f"Gagal memanggil Gemini: {err}")

        # ── Build prompt untuk SELL ──
        sell_ai = []
        if top_sell_candidates:
            headlines_sell = {r['ticker']: get_headlines_for_ticker(r['ticker']) for r in top_sell_candidates}
            sell_prompt = (
                "Berikut hasil scan teknikal saham dengan sinyal JUAL. "
                "Verifikasi sentimen berita TERBARU. "
                'KELUARKAN HANYA JSON array: [{"ticker": "BBRI", "sentiment_score": -0.5..0.5, "note": "singkat"}]\n\n'
            )
            for r in top_sell_candidates:
                tick = r['ticker']
                headlines = headlines_sell.get(tick, ["(tidak ada berita)"])
                sell_prompt += f"{tick} | Tech Score: {r['techScore']:.3f} | Est Return: {r['muEst']*100:.2f}% | Berita: {'; '.join(headlines)}\n"

            try:
                raw_s, err_s = call_gemini_auto_rotate(sell_prompt)
                if raw_s:
                    start_s = raw_s.rfind('[')
                    if start_s != -1:
                        json_s = raw_s[start_s:].strip()
                        if json_s.startswith("```json"):
                            json_s = json_s[7:]
                        if json_s.endswith("```"):
                            json_s = json_s[:-3]
                        sell_ai = json.loads(json_s)
            except Exception:
                pass

        # ── Simpan ke session_state & rerun ──
        st.session_state['ai_crosscheck_buy'] = sentiments
        st.session_state['ai_crosscheck_sell'] = sell_ai
        st.session_state['ai_crosscheck_done'] = True
        st.rerun()
