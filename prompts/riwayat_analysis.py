"""Prompt untuk analisis riwayat global (analisis_riwayat_global).

Versi revisi — input berupa STATISTIK AGREGAT (bukan raw rows), jadi suffix
diarahkan ke analisis pola & strategi, bukan listing saham individual.
"""

RIWAYAT_ANALYSIS_SUFFIX = (
    "\nBerdasarkan statistik agregat di atas, berikan analisis ringkas (Bahasa Indonesia):\n"
    "- **Kombinasi paling profitable & paling merugikan** — mode/rezim/sinyal/sentimen mana\n"
    "  yang punya win rate tertinggi vs terendah. Sebutkan angka WR-nya.\n"
    "- **Tren win rate** — apakah performa membaik, stagnan, atau menurun? Bandingkan\n"
    "  10 trade terakhir vs 10 sebelumnya (kalau data tersedia).\n"
    "- **Risiko entry miss** — kalau entry miss rate tinggi (>30%), sinyal sering tidak\n"
    "  tersentuh di harga entry; beri saran konkret (geser limit, tunggu pullback, dll).\n"
    "- **Rekomendasi perbaikan strategi** — 2-3 aksi spesifik berdasarkan pola di atas.\n"
    "  Contoh: 'hindari sinyal X di rezim Y', 'perketat filter RRR minimum', dll.\n"
    "- **Insight tambahan** — observasi lain yang actionable untuk trader.\n"
    "\n"
    "PENTING: Jangan mengarang nama saham spesifik — analisis di level POLA & STRATEGI.\n"
    "Fokus pada angka statistik yang ada. Maksimal 4 paragraf pendek.\n"
)


def build_riwayat_header() -> str:
    return (
        "Berikut adalah STATISTIK AGREGAT dari riwayat analisis saham "
        "(bukan data baris per baris, melainkan ringkasan performa):\n\n"
    )
