"""Unit tests for global sector news & catalyst mapping."""
import pytest
from services.news_client import (
    SECTOR_CATALYSTS,
    get_sector_catalyst,
)


def test_catalyst_direct_mapping():
    # Komoditas batubara
    c_ptba = get_sector_catalyst("PTBA")
    assert c_ptba is not None
    assert c_ptba["key"] == "COAL"
    assert "thermal coal" in c_ptba["query"]

    # Nikel
    c_antm = get_sector_catalyst("ANTM")
    assert c_antm is not None
    assert c_antm["key"] == "NICKEL_EV"

    # Perbankan
    c_bbca = get_sector_catalyst("BBCA")
    assert c_bbca is not None
    assert c_bbca["key"] == "BANKING_MACRO"

    # Migas
    c_medc = get_sector_catalyst("MEDC")
    assert c_medc is not None
    assert c_medc["key"] == "OIL_GAS"

    # Sawit CPO
    c_aali = get_sector_catalyst("AALI")
    assert c_aali is not None
    assert c_aali["key"] == "CPO_AGRI"


def test_catalyst_fallback_yfinance():
    # Saham luar daftar direct tapi info industrinya mengandung kata kunci
    info_gold = {"sector": "Basic Materials", "industry": "Gold Mining"}
    res = get_sector_catalyst("CUSTOM", info_gold)
    assert res is not None
    assert res["key"] == "GOLD_COPPER"

    info_oil = {"sector": "Energy", "industry": "Oil & Gas E&P"}
    res_oil = get_sector_catalyst("CUSTOM2", info_oil)
    assert res_oil is not None
    assert res_oil["key"] == "OIL_GAS"


def test_catalyst_unknown():
    # Saham tidak terdaftar dan info kosong
    res = get_sector_catalyst("UNKNOWN_TICKER", {})
    assert res is None


def test_global_company_query_and_fetch(monkeypatch):
    from services.news_client import build_global_company_query, get_global_company_news

    q = build_global_company_query("TLKM.JK", {"longName": "PT Telkom Indonesia (Persero) Tbk"})
    assert "Telkom Indonesia" in q
    assert "TLKM.JK" in q

    def fake_rss(query_str, num=5, days_back=14, lang="en"):
        assert lang == "en"
        return [
            {"title": "Telkom Indonesia expands data center capacity", "summary": "", "source": "Google News", "published": "", "published_ts": 1700000000},
            {"title": "Unrelated global headline about Apple", "summary": "", "source": "Google News", "published": "", "published_ts": 1700000000},
        ], None

    monkeypatch.setattr("services.news_client.get_google_news_rss", fake_rss)
    get_global_company_news.clear()
    res = get_global_company_news("TLKM", {"longName": "PT Telkom Indonesia (Persero) Tbk"}, num=2)
    assert len(res) == 1
    assert res[0]["source"] == "Global: TLKM"
    assert res[0]["is_global"] is True
