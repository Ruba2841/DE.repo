"""Reference data and symbol resolution for MarketSim Milestone 1.

Owner: Ruba (reference data and symbol resolution).
Plugged into the pipeline by Nada (see the "Interface" section of
docs/symbol_resolution.md).

What this module does
---------------------
1. Loads ``symbols.csv`` and ``symbol_history.csv`` with explicit types.
2. Builds a clean symbol master: one row per ``security_id``, tickers
   normalised, sectors mapped onto the six allowed values, end-of-window
   values reconciled with the history file.
3. Builds ``dim_symbol`` as a Type-2 dimension: one row per security and
   validity interval ``[valid_from, valid_to)`` carrying the ticker, sector
   and shares outstanding that applied in that interval. The interval is
   clipped to ``[listing_date, delisting_date)``. The market index gets its
   own synthetic row with ``is_index = True``.
4. Resolves any table that carries ``ticker`` + an exchange-local
   ``trading_date`` (minute bars, vendor daily bars, events) to
   ``security_id`` as of that date, vectorised. Rows that cannot be
   resolved come back as rejects with reason ``UNKNOWN_SYMBOL``, a detail
   code, the source file and the source row.

Rules (the "symbol resolution policy")
--------------------------------------
* Normalisation: ``ticker.strip().upper()``. No fuzzy matching, ever
  (``ORBT`` vs ``ORBL`` look alike and belong to different companies).
* Effective-date rule: ``effective_date`` in the history file is the first
  trading day the new value applies. A row is valid for dates
  ``valid_from <= trading_date < valid_to``.
* A company exists for dates ``listing_date <= trading_date <
  delisting_date`` (``delisting_date`` is the first day it is no longer
  listed).
* ``UNKNOWN_SYMBOL`` means: the ticker matches no company valid on that
  date. This covers tickers that never existed, an old ticker used after a
  rename, a new ticker used before it, and bars before listing / on or
  after delisting.
* If the ticker is known but the date is missing (unparseable timestamp),
  the row is NOT rejected here: it is returned with
  ``symbol_status = "NO_DATE"`` so the timestamp stage can reject it as
  ``MALFORMED_TIMESTAMP``. A ticker that is never valid on any date is
  ``UNKNOWN_SYMBOL`` regardless of the date, because UNKNOWN_SYMBOL comes
  before MALFORMED_TIMESTAMP in the enum priority order.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
ALLOWED_SECTORS = (
    "Technology",
    "Financials",
    "Healthcare",
    "Energy",
    "Industrials",
    "Consumer",
)

# Raw sector label -> allowed sector. Anything not here and not already
# allowed is an error (we would rather fail loudly than invent a mapping).
SECTOR_MAP = {
    "information technology": "Technology",
    "tech": "Technology",
    "it": "Technology",
    "financial": "Financials",
    "finance": "Financials",
    "health care": "Healthcare",
    "consumer discretionary": "Consumer",
    "consumer staples": "Consumer",
    "industrial": "Industrials",
}

INDEX_TICKER = "INDEX"
INDEX_SECURITY_ID = "INDEX"  # canonical index id, shared with the normalizer: same as the bar ticker and sim_runs.json

EXCHANGE_TZ = "America/New_York"  # exchange_calendar.csv timezone column
OPEN_END = pd.Timestamp("2262-04-11")  # max date pandas datetime64[ns] can hold; means "still valid"
REJECT_REASON = "UNKNOWN_SYMBOL"

# Detail codes for rows that do not resolve (reason is always UNKNOWN_SYMBOL)
D_NOT_IN_REFERENCE = "ticker_not_in_reference"   # e.g. ZZZT
D_BEFORE_LISTING = "before_listing"
D_AFTER_DELISTING = "on_or_after_delisting"
D_NOT_VALID_ON_DATE = "ticker_not_valid_on_date"  # e.g. ORBT after 2025-03-17
D_MISSING_TICKER = "missing_ticker"

STATUS_RESOLVED = "RESOLVED"
STATUS_UNKNOWN = "UNKNOWN_SYMBOL"
STATUS_NO_DATE = "NO_DATE"


@dataclass
class Finding:
    """One data-quality finding: what, how it was detected, what we decided."""

    file: str
    key: str
    problem: str
    detection: str
    decision: str
    rows_affected: int = 1

    def as_dict(self) -> dict:
        return self.__dict__.copy()


@dataclass
class ReferenceData:
    master: pd.DataFrame
    dim_symbol: pd.DataFrame
    findings: list[Finding] = field(default_factory=list)

    def findings_frame(self) -> pd.DataFrame:
        return pd.DataFrame([f.as_dict() for f in self.findings])


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def normalise_ticker(s: pd.Series) -> pd.Series:
    """Upper-case and trim; empty strings become <NA>."""
    out = s.astype("string").str.strip().str.upper()
    return out.mask(out == "")


def load_symbols(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""])
    df.insert(0, "source_row", np.arange(len(df)) + 2)  # 1-based line number incl. header
    for c in ("listing_date", "delisting_date"):
        df[c] = pd.to_datetime(df[c], format="%Y-%m-%d", errors="raise")
    df["shares_outstanding"] = pd.to_numeric(df["shares_outstanding"]).astype("Int64")
    return df


def load_symbol_history(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""])
    df.insert(0, "source_row", np.arange(len(df)) + 2)
    df["effective_date"] = pd.to_datetime(df["effective_date"], format="%Y-%m-%d", errors="raise")
    bad = ~df["change_type"].isin(["ticker", "sector", "shares_outstanding"])
    if bad.any():
        raise ValueError(f"unknown change_type in symbol_history: {df.loc[bad, 'change_type'].tolist()}")
    return df


def index_ticker_from_sim_runs(path: str | Path) -> str:
    """The index ticker as declared in sim_runs.json (universe.index.ticker)."""
    runs = json.loads(Path(path).read_text())
    tickers = {r["universe"]["index"]["ticker"] for r in runs}
    if len(tickers) != 1:
        raise ValueError(f"runs disagree on the index ticker: {tickers}")
    return tickers.pop()


def _map_sector(raw: str) -> str:
    if raw in ALLOWED_SECTORS:
        return raw
    key = str(raw).strip().lower()
    for allowed in ALLOWED_SECTORS:
        if key == allowed.lower():
            return allowed
    if key in SECTOR_MAP:
        return SECTOR_MAP[key]
    raise ValueError(f"sector {raw!r} cannot be mapped to {ALLOWED_SECTORS}")


# ---------------------------------------------------------------------------
# Symbol master (one row per security_id, end-of-window values)
# ---------------------------------------------------------------------------
def build_symbol_master(symbols: pd.DataFrame, history: pd.DataFrame) -> tuple[pd.DataFrame, list[Finding]]:
    findings: list[Finding] = []
    s = symbols.copy()
    s["ticker_raw"] = s["ticker"]
    s["ticker"] = normalise_ticker(s["ticker"])
    s["company_name"] = s["company_name"].str.strip()

    # 1. Ticker formatting problems
    for _, r in s[s["ticker"] != s["ticker_raw"]].iterrows():
        findings.append(Finding(
            "symbols.csv", r.security_id,
            f"ticker {r.ticker_raw!r} is not upper-case/trimmed (line {r.source_row})",
            "compare ticker with ticker.strip().upper()",
            f"normalise to {r.ticker!r}"))

    # 2. Duplicate security_id
    s["_name_key"] = s["company_name"].str.upper()
    dup = s[s.duplicated("security_id", keep=False)]
    for sid, g in dup.groupby("security_id"):
        cols = ["ticker", "_name_key", "sector", "listing_date", "delisting_date", "shares_outstanding"]
        same = len(g[cols].astype(str).drop_duplicates()) == 1
        if not same:
            raise ValueError(f"{sid} has conflicting duplicate rows; resolve by hand:\n{g}")
        # keep the best-formatted row: ticker already upper and name not all-caps
        g = g.assign(_score=(g["ticker_raw"] == g["ticker"]).astype(int)
                     + (g["company_name"] != g["company_name"].str.upper()).astype(int))
        keep = g.sort_values(["_score", "source_row"], ascending=[False, True]).index[0]
        dropped = [i for i in g.index if i != keep]
        findings.append(Finding(
            "symbols.csv", sid,
            f"security_id appears {len(g)} times (lines {g.source_row.tolist()}); "
            f"the copies differ only in letter case ({g.ticker_raw.tolist()}, {g.company_name.tolist()})",
            "duplicated('security_id'); then compare all columns case-insensitively",
            f"keep line {s.loc[keep, 'source_row']} (proper case), drop line(s) {s.loc[dropped, 'source_row'].tolist()}",
            rows_affected=len(dropped)))
        s = s.drop(index=dropped)

    # 3. Sector vocabulary
    s["sector_raw"] = s["sector"]
    s["sector"] = s["sector"].map(_map_sector)
    for _, r in s[s["sector"] != s["sector_raw"]].iterrows():
        findings.append(Finding(
            "symbols.csv", r.security_id,
            f"sector {r.sector_raw!r} is not one of the 6 allowed values",
            "sector not in ALLOWED_SECTORS",
            f"map to {r.sector!r}"))

    # 4. Duplicate tickers across different securities (would make resolution ambiguous)
    clash = s[s.duplicated("ticker", keep=False)]
    if len(clash):
        raise ValueError(f"ticker shared by several securities at end of window:\n{clash}")

    # 5. End-of-window values must equal the last new_value in history
    h = history.sort_values(["security_id", "change_type", "effective_date"])
    last = h.groupby(["security_id", "change_type"]).tail(1)
    for _, r in last.iterrows():
        sid, ct = r.security_id, r.change_type
        if sid not in set(s.security_id):
            raise ValueError(f"symbol_history line {r.source_row}: {sid} not in symbols.csv")
        idx = s.index[s.security_id == sid][0]
        cur = s.at[idx, ct]
        new = r.new_value
        if ct == "ticker":
            new = new.strip().upper()
        elif ct == "sector":
            new = _map_sector(new)
        elif ct == "shares_outstanding":
            new = int(new)
            cur = int(cur)
        if cur != new:
            findings.append(Finding(
                "symbols.csv / symbol_history.csv", sid,
                f"symbols.csv {ct}={cur!r} but history changes it to {new!r} from "
                f"{r.effective_date.date()}; symbols.csv should hold the end-of-window value",
                "compare each security's last history new_value with symbols.csv",
                f"trust the dated history record: end-of-window {ct} = {new!r}"))
            s.at[idx, ct] = new

    master = s[["security_id", "ticker", "company_name", "sector", "listing_date",
                "delisting_date", "shares_outstanding", "source_row"]].copy()
    master["is_index"] = False
    master = master.sort_values("security_id").reset_index(drop=True)
    return master, findings


# ---------------------------------------------------------------------------
# Type-2 dimension
# ---------------------------------------------------------------------------
def build_dim_symbol(master: pd.DataFrame, history: pd.DataFrame,
                     index_ticker: str = INDEX_TICKER,
                     index_valid_from: pd.Timestamp | str = "1900-01-01") -> tuple[pd.DataFrame, list[Finding]]:
    """One row per (security, validity interval). valid_to is exclusive."""
    findings: list[Finding] = []
    tracked = ["ticker", "sector", "shares_outstanding"]
    rows = []
    for _, m in master.iterrows():
        h = history[history.security_id == m.security_id].sort_values("effective_date")
        # Walk the history backwards from the end-of-window state to get the initial state
        state = {c: m[c] for c in tracked}
        for _, r in h.iloc[::-1].iterrows():
            old, new = r.old_value, r.new_value
            if r.change_type == "ticker":
                old, new = old.strip().upper(), new.strip().upper()
            elif r.change_type == "sector":
                old, new = _map_sector(old), _map_sector(new)
            else:
                old, new = int(old), int(new)
            if state[r.change_type] != new:
                raise ValueError(f"history chain broken for {m.security_id} {r.change_type}: "
                                 f"expected {state[r.change_type]!r}, history says {new!r}")
            state[r.change_type] = old
        start = m.listing_date
        end = m.delisting_date if pd.notna(m.delisting_date) else OPEN_END
        cuts = sorted({d for d in h.effective_date if start < d < end})
        bounds = [start] + cuts + [end]
        for i in range(len(bounds) - 1):
            if i > 0:
                for _, r in h[h.effective_date == bounds[i]].iterrows():
                    v = r.new_value
                    if r.change_type == "ticker":
                        v = v.strip().upper()
                    elif r.change_type == "sector":
                        v = _map_sector(v)
                    else:
                        v = int(v)
                    state[r.change_type] = v
            rows.append({
                "security_id": m.security_id,
                **state,
                "company_name": m.company_name,
                "valid_from": bounds[i],
                "valid_to": bounds[i + 1],
                "listing_date": m.listing_date,
                "delisting_date": m.delisting_date,
                "is_index": False,
            })
        for _, r in h[(h.effective_date <= start) | (h.effective_date >= end)].iterrows():
            findings.append(Finding("symbol_history.csv", m.security_id,
                                    f"change effective {r.effective_date.date()} is outside the listing period",
                                    "effective_date vs listing/delisting dates", "ignored for intervals"))

    rows.append({
        "security_id": INDEX_SECURITY_ID, "ticker": index_ticker, "sector": pd.NA,
        "shares_outstanding": pd.NA, "company_name": "MarketSim cap-weighted index",
        "valid_from": pd.Timestamp(index_valid_from), "valid_to": OPEN_END,
        "listing_date": pd.NaT, "delisting_date": pd.NaT, "is_index": True,
    })
    dim = pd.DataFrame(rows)
    dim["shares_outstanding"] = dim["shares_outstanding"].astype("Int64")
    dim["sector"] = dim["sector"].astype("string")
    dim["is_current"] = dim["valid_to"].eq(OPEN_END) | (
        dim.groupby("security_id")["valid_from"].transform("max") == dim["valid_from"])
    dim = dim.sort_values(["security_id", "valid_from"]).reset_index(drop=True)
    dim.insert(0, "symbol_sk", np.arange(1, len(dim) + 1))
    _assert_no_overlap(dim)
    return dim, findings


def _assert_no_overlap(dim: pd.DataFrame) -> None:
    """No ticker may point to two securities on the same date (ambiguity guard)."""
    d = dim.sort_values(["ticker", "valid_from"])
    prev_to = d.groupby("ticker")["valid_to"].shift()
    prev_sid = d.groupby("ticker")["security_id"].shift()
    bad = d[(prev_to > d["valid_from"]) & (prev_sid != d["security_id"])]
    if len(bad):
        raise ValueError(f"ambiguous ticker mapping (overlapping intervals):\n{bad}")
    d = dim.sort_values(["security_id", "valid_from"])
    prev_to = d.groupby("security_id")["valid_to"].shift()
    if (prev_to.notna() & (prev_to != d["valid_from"])).any():
        raise ValueError("gaps/overlaps inside a security's own history")


def build_reference(symbols_path: str | Path, history_path: str | Path,
                    sim_runs_path: str | Path | None = None) -> ReferenceData:
    symbols = load_symbols(symbols_path)
    history = load_symbol_history(history_path)
    master, f1 = build_symbol_master(symbols, history)
    idx_ticker = index_ticker_from_sim_runs(sim_runs_path) if sim_runs_path else INDEX_TICKER
    dim, f2 = build_dim_symbol(master, history, index_ticker=idx_ticker)
    return ReferenceData(master=master, dim_symbol=dim, findings=f1 + f2)


# ---------------------------------------------------------------------------
# Resolution
# ---------------------------------------------------------------------------
RESOLVED_COLS = ["security_id", "symbol_sk", "sector", "is_index", "shares_outstanding"]


def resolve_pairs(pairs: pd.DataFrame, dim: pd.DataFrame) -> pd.DataFrame:
    """Resolve distinct (ticker_norm, trading_date) pairs.

    Interval join done on the small set of distinct pairs (a few thousand)
    instead of the 4.3M bars, then merged back by the caller.
    """
    cand = pairs.merge(dim, left_on="ticker_norm", right_on="ticker", how="left", suffixes=("", "_dim"))
    in_iv = (cand["trading_date"] >= cand["valid_from"]) & (cand["trading_date"] < cand["valid_to"])
    hit = cand[in_iv]
    n = hit.groupby(["ticker_norm", "trading_date"]).size()
    if (n > 1).any():  # guarded by _assert_no_overlap, kept as a belt-and-braces check
        raise ValueError(f"ambiguous resolution for {n[n > 1].index.tolist()[:5]}")
    hit = hit[["ticker_norm", "trading_date"] + RESOLVED_COLS]
    out = pairs.merge(hit, on=["ticker_norm", "trading_date"], how="left")

    # explain the misses
    known = set(dim["ticker"])
    first_seen = dim.groupby("ticker").agg(lst=("listing_date", "min"), dl=("delisting_date", "max"),
                                           vf=("valid_from", "min"), vt=("valid_to", "max"))
    out = out.merge(first_seen, left_on="ticker_norm", right_index=True, how="left")
    miss = out["security_id"].isna()
    detail = pd.Series(pd.NA, index=out.index, dtype="string")
    detail[miss & out["ticker_norm"].isna()] = D_MISSING_TICKER
    detail[miss & out["ticker_norm"].notna() & ~out["ticker_norm"].isin(known)] = D_NOT_IN_REFERENCE
    k = miss & out["ticker_norm"].isin(known) & out["trading_date"].notna()
    detail[k & (out["trading_date"] < out["lst"])] = D_BEFORE_LISTING
    detail[k & out["dl"].notna() & (out["trading_date"] >= out["dl"])] = D_AFTER_DELISTING
    detail[k & detail.isna()] = D_NOT_VALID_ON_DATE
    out["symbol_detail"] = detail

    status = pd.Series(STATUS_RESOLVED, index=out.index, dtype="string")
    status[miss] = STATUS_UNKNOWN
    status[miss & out["ticker_norm"].isin(known) & out["trading_date"].isna()] = STATUS_NO_DATE
    out["symbol_status"] = status
    out["is_index"] = out["is_index"].astype("boolean")
    return out.drop(columns=["lst", "dl", "vf", "vt"])


def resolve_frame(df: pd.DataFrame, dim: pd.DataFrame, *, source_file: str,
                  ticker_col: str = "ticker", date_col: str = "trading_date",
                  row_col: str = "source_row") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Attach security_id (as of each row's date) to any table.

    Parameters
    ----------
    df : must have ``ticker_col`` and ``date_col`` (exchange-local trading
         date, datetime64 normalised to midnight, NaT if unknown). If
         ``row_col`` is missing, the 0-based positional row is used.
    dim : output of :func:`build_dim_symbol`.

    Returns
    -------
    accepted : ``df`` rows with symbol_status in {RESOLVED, NO_DATE}, with
        columns ticker_as_traded, security_id, symbol_sk, sector, is_index,
        shares_outstanding, symbol_status added.
    rejects : rows that are UNKNOWN_SYMBOL, columns source_file,
        source_row, reject_reason, reject_detail, raw_payload.
    """
    work = df.copy()
    if row_col not in work.columns:
        work[row_col] = np.arange(len(work))
    work["ticker_as_traded"] = work[ticker_col]
    work["ticker_norm"] = normalise_ticker(work[ticker_col])
    td = pd.to_datetime(work[date_col], errors="coerce")
    if getattr(td.dt, "tz", None) is not None:
        raise ValueError("trading_date must be a naive exchange-local date")
    work["_td"] = td.dt.normalize()

    pairs = (work[["ticker_norm", "_td"]].drop_duplicates()
             .rename(columns={"_td": "trading_date"}))
    res = resolve_pairs(pairs, dim).rename(columns={"trading_date": "_td"})
    keep = RESOLVED_COLS + ["symbol_status", "symbol_detail"]
    work = work.drop(columns=[c for c in keep if c in work.columns])
    work = work.merge(res[["ticker_norm", "_td"] + keep], on=["ticker_norm", "_td"], how="left",
                      validate="many_to_one")
    work.index = df.index if len(work) == len(df) else work.index

    rej_mask = work["symbol_status"] == STATUS_UNKNOWN
    payload_cols = list(df.columns)
    rej = work.loc[rej_mask]
    rejects = pd.DataFrame({
        "source_file": source_file,
        "source_row": rej[row_col].to_numpy(),
        "reject_reason": REJECT_REASON,
        "reject_detail": rej["symbol_detail"].to_numpy(),
        "raw_payload": [json.dumps(r, default=str) for r in rej[payload_cols].to_dict("records")],
    })
    accepted = work.loc[~rej_mask].drop(columns=["ticker_norm", "_td", "symbol_detail"])
    return accepted, rejects


def resolve_symbol(ticker: str, when, dim: pd.DataFrame) -> str | None:
    """Scalar convenience wrapper: security_id for one ticker on one date, or None."""
    ts = pd.Timestamp(when)
    if ts.tzinfo is not None:  # convert to exchange-local date first
        ts = ts.tz_convert(EXCHANGE_TZ).tz_localize(None)
    pairs = pd.DataFrame({"ticker_norm": normalise_ticker(pd.Series([ticker])),
                          "trading_date": [ts.normalize()]})
    r = resolve_pairs(pairs, dim)
    sid = r.at[0, "security_id"]
    return None if pd.isna(sid) else sid


# ---------------------------------------------------------------------------
# Index verification helper
# ---------------------------------------------------------------------------
def cap_weighted_check(bars: pd.DataFrame) -> pd.DataFrame:
    """Check that the index level is a cap-weighted aggregate of its constituents.

    ``bars`` must already be resolved (security_id, is_index,
    shares_outstanding, trading_date) and carry run_id, ts, close, volume,
    received_at. Per run, on minutes where every constituent listed that day
    has a bar, we compute ``k = index_close / sum(close * shares)``. If the
    index is cap-weighted, k is constant within a day (it only moves when the
    divisor changes). We report the median within-day coefficient of
    variation of k, the correlation of index level with total market cap, and
    the median ratio of index volume to summed constituent volume.
    """
    b = bars[bars["security_id"].notna()]
    if "received_at" in b.columns:
        b = b.sort_values("received_at")
    b = b.drop_duplicates(["run_id", "ticker_as_traded", "ts"])
    isx = b["is_index"].astype(bool)
    idx = b[isx].set_index(["run_id", "ts"])[["close", "volume", "trading_date"]]
    stk = b[~isx].copy()
    stk["cap"] = stk["close"] * stk["shares_outstanding"].astype(float)
    agg = stk.groupby(["run_id", "ts"]).agg(cap=("cap", "sum"), vol=("volume", "sum"), n=("cap", "size"))
    j = idx.join(agg, how="inner")
    full = j.groupby(["run_id", "trading_date"])["n"].transform("max")
    j = j[j["n"] == full]
    j["k"] = j["close"] / j["cap"]
    out = []
    for run, g in j.groupby(level=0):
        cv = g.groupby("trading_date")["k"].agg(lambda x: x.std() / x.mean())
        out.append({
            "run_id": run,
            "complete_minutes": int(len(g)),
            "median_within_day_cv_of_k": float(cv.median()),
            "corr_level_vs_total_cap": float(g["close"].corr(g["cap"])),
            "median_index_vol_over_sum_vol": float((g["volume"] / g["vol"]).median()),
            "index_first_close": float(g["close"].iloc[0]),
        })
    return pd.DataFrame(out)
