"""Tests for cleaning.symbols. Run from M1/:  python -m pytest tests -q

The fixtures are small copies of the real reference rows that matter, so the
tests run without the 50 MB dataset.
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cleaning import symbols as sym  # noqa: E402

SYMBOLS = """security_id,ticker,company_name,sector,listing_date,delisting_date,shares_outstanding
SEC009,ISTK,Iston Therapeutics,Healthcare,2022-09-03,,320000000
SEC010,JORV,Joria Energy,Energy,2023-10-03,,414000000
SEC013,MARB,Maron Systems,Information Technology,2021-01-03,,407000000
SEC015,ORBL,Orbon Therapeutics,Healthcare,2023-03-03,,69000000
SEC017,ORBX,Quaon Industries,Industrials,2020-05-03,,725000000
SEC022,VALX,Valia Energy,Energy,2020-10-03,,705000000
SEC025,YARL,Yaron Systems,Technology,2023-01-03,2025-04-30,842000000
SEC029,CELK,Celon Industries,Industrials,2025-03-03,,670000000
SEC009,istk,ISTON THERAPEUTICS,Healthcare,2022-09-03,,320000000
"""
HISTORY = """security_id,change_type,old_value,new_value,effective_date
SEC017,ticker,ORBT,ORBX,2025-03-17
SEC022,sector,Energy,Technology,2025-05-01
SEC010,shares_outstanding,207000000,414000000,2025-04-01
"""


@pytest.fixture(scope="module")
def ref(tmp_path_factory):
    d = tmp_path_factory.mktemp("ref")
    (d / "symbols.csv").write_text(SYMBOLS)
    (d / "symbol_history.csv").write_text(HISTORY)
    return sym.build_reference(d / "symbols.csv", d / "symbol_history.csv")


@pytest.fixture(scope="module")
def dim(ref):
    return ref.dim_symbol


# --- historical ticker change (ORBT -> ORBX on 2025-03-17) -----------------
def test_old_ticker_before_rename(dim):
    assert sym.resolve_symbol("ORBT", "2025-03-14", dim) == "SEC017"


def test_new_ticker_on_effective_date(dim):
    assert sym.resolve_symbol("ORBX", "2025-03-17", dim) == "SEC017"


def test_old_ticker_after_rename_is_unknown(dim):
    # policy: strict effective date, no grace period
    assert sym.resolve_symbol("ORBT", "2025-03-20", dim) is None


def test_new_ticker_before_rename_is_unknown(dim):
    assert sym.resolve_symbol("ORBX", "2025-03-14", dim) is None


def test_utc_timestamp_converted_to_exchange_date(dim):
    # 2025-03-17 01:00 UTC is still 2025-03-16 in New York -> ORBT era
    assert sym.resolve_symbol("ORBT", pd.Timestamp("2025-03-17 01:00", tz="UTC"), dim) == "SEC017"
    assert sym.resolve_symbol("ORBX", pd.Timestamp("2025-03-17 01:00", tz="UTC"), dim) is None


# --- ambiguous / look-alike mappings ----------------------------------------
def test_lookalike_tickers_never_fuzzy_match(dim):
    assert sym.resolve_symbol("ORBL", "2025-03-20", dim) == "SEC015"
    assert sym.resolve_symbol("ORB", "2025-03-20", dim) is None
    assert sym.resolve_symbol("ORBT ", "2025-03-14", dim) == "SEC017"  # trim only


def test_case_and_whitespace_normalised(dim):
    assert sym.resolve_symbol("istk", "2025-02-03", dim) == "SEC009"
    assert sym.resolve_symbol("  Istk ", "2025-02-03", dim) == "SEC009"


def test_overlapping_ticker_is_rejected_at_build(tmp_path):
    bad = SYMBOLS + "SEC099,ORBT,Clash Corp,Energy,2024-01-02,,1\n"
    (tmp_path / "s.csv").write_text(bad)
    (tmp_path / "h.csv").write_text(HISTORY)
    with pytest.raises(ValueError, match="ambiguous"):
        sym.build_reference(tmp_path / "s.csv", tmp_path / "h.csv")


# --- reference cleaning -----------------------------------------------------
def test_master_one_row_per_security(ref):
    m = ref.master
    assert m.security_id.is_unique
    assert len(m) == 8
    assert m.set_index("security_id").at["SEC009", "ticker"] == "ISTK"


def test_sectors_mapped_to_allowed(ref):
    m = ref.master.set_index("security_id")
    assert set(m.sector) <= set(sym.ALLOWED_SECTORS)
    assert m.at["SEC013", "sector"] == "Technology"
    assert m.at["SEC022", "sector"] == "Technology"  # end-of-window value from history


def test_sector_is_time_aware(dim):
    d = dim[dim.security_id == "SEC022"].set_index("valid_from")
    assert d.loc[pd.Timestamp("2020-10-03"), "sector"] == "Energy"
    assert d.loc[pd.Timestamp("2025-05-01"), "sector"] == "Technology"


def test_shares_change_versioned(dim):
    bars = pd.DataFrame({"ticker": ["JORV", "JORV"], "trading_date": ["2025-03-31", "2025-04-01"]})
    acc, _ = sym.resolve_frame(bars, dim, source_file="t")
    assert acc.shares_outstanding.tolist() == [207000000, 414000000]


def test_findings_logged(ref):
    keys = ref.findings_frame().key.tolist()
    assert keys.count("SEC009") == 2 and "SEC013" in keys and "SEC022" in keys


# --- unknowns, index, listing window -----------------------------------------
def test_unknown_ticker_rejected_with_provenance(dim):
    bars = pd.DataFrame({"run_id": ["RUN-2025A"] * 2, "ticker": ["ZZZT", "MARB"],
                         "trading_date": ["2025-03-17"] * 2, "source_row": [1425976, 7]})
    acc, rej = sym.resolve_frame(bars, dim, source_file="bars_1m.parquet")
    assert len(acc) == 1 and acc.security_id.iloc[0] == "SEC013"
    r = rej.iloc[0]
    assert (r.source_file, r.source_row, r.reject_reason, r.reject_detail) == (
        "bars_1m.parquet", 1425976, "UNKNOWN_SYMBOL", sym.D_NOT_IN_REFERENCE)
    assert '"ZZZT"' in r.raw_payload


def test_index_resolves_to_synthetic_id(dim):
    bars = pd.DataFrame({"ticker": ["INDEX"], "trading_date": ["2025-01-02"]})
    acc, rej = sym.resolve_frame(bars, dim, source_file="t")
    assert acc.security_id.iloc[0] == sym.INDEX_SECURITY_ID == "INDEX"  # contract with the normalizer
    assert bool(acc.is_index.iloc[0]) and pd.isna(acc.sector.iloc[0]) and rej.empty


def test_delisted_symbol(dim):
    assert sym.resolve_symbol("YARL", "2025-04-29", dim) == "SEC025"
    bars = pd.DataFrame({"ticker": ["YARL"], "trading_date": ["2025-04-30"]})
    _, rej = sym.resolve_frame(bars, dim, source_file="t")
    assert rej.reject_detail.tolist() == [sym.D_AFTER_DELISTING]


def test_before_listing(dim):
    bars = pd.DataFrame({"ticker": ["CELK", "CELK"], "trading_date": ["2025-02-28", "2025-03-03"]})
    acc, rej = sym.resolve_frame(bars, dim, source_file="t")
    assert acc.security_id.tolist() == ["SEC029"]
    assert rej.reject_detail.tolist() == [sym.D_BEFORE_LISTING]


def test_known_ticker_without_date_is_deferred(dim):
    bars = pd.DataFrame({"ticker": ["MARB", "ZZZT"], "trading_date": [pd.NaT, pd.NaT]})
    acc, rej = sym.resolve_frame(bars, dim, source_file="t")
    assert acc.symbol_status.tolist() == ["NO_DATE"]       # -> MALFORMED_TIMESTAMP later
    assert rej.reject_detail.tolist() == [sym.D_NOT_IN_REFERENCE]  # UNKNOWN_SYMBOL wins


def test_row_count_preserved(dim):
    bars = pd.DataFrame({"ticker": ["MARB", "ZZZT", "INDEX", "ORBT"] * 50,
                         "trading_date": ["2025-03-20"] * 200})
    acc, rej = sym.resolve_frame(bars, dim, source_file="t")
    assert len(acc) + len(rej) == len(bars)
    assert len(rej) == 100  # ZZZT and ORBT (after the rename)
