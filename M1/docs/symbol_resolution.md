# Reference data and symbol resolution

Owner: Ruba. Code: `cleaning/symbols.py`. Tests: `tests/test_symbols.py`.
Profiling: `profiling/profile_symbols.py` (full output in `output/profile_symbols_output.txt`).

This section goes into the M1 data dictionary and data-quality findings.

## 1. Data inventory: reference files

| File | Format / read as | Rows | Grain | Key |
|---|---|---|---|---|
| `symbols.csv` | CSV, every column `dtype=str`, then dates parsed with `%Y-%m-%d`, shares as `Int64` | 31 raw, **30** after cleaning | one listed company, end-of-window values | `security_id` |
| `symbol_history.csv` | CSV, `dtype=str`, `effective_date` parsed with `%Y-%m-%d` | 3 | one change to one attribute | (`security_id`, `change_type`, `effective_date`) |
| `sim_runs.json` (used here only for `universe.index.ticker`) | JSON | 4 | one run export | `run_id` |

Profile of `symbols.csv` before any fix: 31 rows, 30 unique `security_id`, 31 unique raw tickers but 30 after upper/trim, no nulls except `delisting_date` (30 of 31 empty), 7 sector labels (6 allowed + `Information Technology`). Two companies list inside the 2025-01-02 to 2025-06-30 window (CELK 2025-03-03, DOVV 2025-05-12) and one delists (YARL, first non-listed day 2025-04-30).

Tickers used by other files: `bars_1m.parquet` 33 distinct tickers (31 company tickers, since SEC017 trades as ORBT and then ORBX, plus `INDEX` and `ZZZT`), `vendor_daily.csv` 32, `events.json` 31.

## 2. Data-quality findings (reference data)

| # | File / key | Problem | How detected | Decision |
|---|---|---|---|---|
| R1 | symbols.csv, SEC009 | `security_id` appears twice (lines 10 and 32). Line 32 is `istk` / `ISTON THERAPEUTICS`, otherwise identical | `duplicated('security_id')`, then comparing all columns case-insensitively | Keep line 10, drop line 32. The build fails loudly if duplicate rows ever disagree on anything other than case |
| R2 | symbols.csv, SEC009 | Ticker `istk` is lower-case | `ticker != ticker.strip().upper()` | Normalise every ticker (reference and bars) with `strip().upper()` |
| R3 | symbols.csv, SEC013 | Sector `Information Technology` is not one of the 6 allowed values | `~sector.isin(ALLOWED_SECTORS)` | Map to `Technology` via an explicit `SECTOR_MAP`; unmapped labels raise an error instead of being guessed |
| R4 | symbols.csv vs symbol_history.csv, SEC022 | History reclassifies VALX Energy to Technology from 2025-05-01, but symbols.csv still says Energy although it should hold the end-of-window value | For each security, compare the last `new_value` in history with symbols.csv | Trust the dated history record: end-of-window sector = Technology. Bars before 2025-05-01 get Energy, from 2025-05-01 Technology |
| R5 | symbol_history.csv, SEC017 | Ticker rename ORBT to ORBX effective 2025-03-17. ORBT also looks like ORBL (SEC015, a different company) and the company name (Quaon) does not match either ticker | Reading history; look-alike check by eye | Exact matching only, never fuzzy. Rename handled by the Type-2 dimension |
| R6 | symbol_history.csv, SEC010 | Shares outstanding 207M to 414M on 2025-04-01. Matches `events.json` EV0032, a 2:1 split of JORV on 2025-04-01 | Reading history, cross-check with events | Versioned in `dim_symbol` (shares as of each date). **Hand-off:** whoever builds `adj_factor` must adjust JORV prices before 2025-04-01 |
| R7 | symbols.csv, SEC025 / SEC029 / SEC030 | YARL delists 2025-04-30; CELK and DOVV list mid-window | Listing/delisting dates inside the window | Validity of every dim row is clipped to `[listing_date, delisting_date)` |
| R8 | events.json, EV0016 / EV0021 / EV0055 | Earnings events for CELK on 2025-02-14 and DOVV on 2025-03-06 (before listing), and YARL on 2025-05-30 (after delisting) | Resolving the event ticker as of the event's exchange-local date | Rejected as `UNKNOWN_SYMBOL` (`before_listing` / `on_or_after_delisting`). No bars exist for these companies on those dates, so nothing downstream is affected |
| R9 | bars_1m.parquet, ZZZT | Ticker `ZZZT` is not in symbols.csv. 392 bars, all RUN-2025A, all 2025-03-17 (the ORBX rename day), 390 distinct minutes (2 duplicates), every bar has identical OHLCV = 119.24/119.31/119.24/119.29/9869. Its close equals ARVT's 09:30 close that day | Anti-join of bar tickers against the dimension; then profiling the rows | Reject as `UNKNOWN_SYMBOL` (`ticker_not_in_reference`). It is a frozen phantom feed, not a renamed company. It is not ORBX: ORBX has its own 390 normal bars that day at ~161. We do not remap it |

## 3. Symbol resolution policy

**Model.** `dim_symbol` is a Type-2 dimension: one row per security and interval, with `symbol_sk, security_id, ticker, sector, shares_outstanding, company_name, valid_from, valid_to, listing_date, delisting_date, is_index, is_current`. `valid_to` is exclusive. An open interval ends on 2262-04-11 (the last date pandas can store). 30 companies give 34 rows (SEC010, SEC017 and SEC022 have two versions each), plus 1 index row.

How intervals are built: start from the cleaned end-of-window values, walk `symbol_history.csv` backwards to get the starting values (checking that each `new_value` matches the state it replaces), then cut the period `[listing_date, delisting_date)` at each `effective_date`.

**Normalisation.** `ticker.strip().upper()` on both sides. Nothing else: no prefix, fuzzy or similarity matching.

**Effective-date rule.** `effective_date` is the first trading day the new value applies. A row matches when `valid_from <= trading_date < valid_to`, where `trading_date` is the bar's date in exchange-local time (America/New_York, from `exchange_calendar.csv`). The date is taken from the bar's start, after time-zone normalisation; for RUN-2025B, which exports UTC, a bar at 2025-03-17 01:00Z belongs to 2025-03-16.

**No grace period.** ORBT on or after 2025-03-17, or ORBX before it, does not resolve. This follows the enum definition: `UNKNOWN_SYMBOL` means the ticker matches no company valid on the bar's date.

**Listing and delisting.** A company is valid on `listing_date <= trading_date < delisting_date`. Bars outside that range are `UNKNOWN_SYMBOL`, with detail `before_listing` or `on_or_after_delisting`.

**Ambiguity guard.** Building the dimension fails if one ticker maps to two securities on overlapping dates, or if one security's intervals have gaps/overlaps. So a (ticker, date) pair can resolve to at most one `security_id`.

**Index handling.** `INDEX` is the market index (see section 4). It gets `security_id = INDEX` (the same string as its ticker and as `sim_runs.json`; this is the one canonical index ID shared with the normalizer), `is_index = true`, `sector = null`, `shares_outstanding = null`, valid for all dates. Metrics exclude it from cross-sectional averages by filtering `is_index = false`.

**Missing dates.** If the ticker is known but the bar has no usable date (unparseable `ts`), the row is not rejected here. It comes back with `symbol_status = NO_DATE`, so the timestamp stage rejects it as `MALFORMED_TIMESTAMP`. If the ticker is unknown on every date, it is `UNKNOWN_SYMBOL` whatever the date, because `UNKNOWN_SYMBOL` comes before `MALFORMED_TIMESTAMP` in the enum order.

**Enum order.** `DUPLICATE_BAR` comes before `UNKNOWN_SYMBOL`, so deduplication runs before resolution. For ZZZT that means 2 `DUPLICATE_BAR` + 390 `UNKNOWN_SYMBOL`.

**Reject detail codes** (the reason is always `UNKNOWN_SYMBOL`; detail is for our reporting only): `ticker_not_in_reference`, `ticker_not_valid_on_date`, `before_listing`, `on_or_after_delisting`, `missing_ticker`.

## 4. Index identification

`INDEX` is the market index:

1. It is declared in `sim_runs.json` as `universe.index.ticker = "INDEX"`, `method = cap_weighted`, `base_level = 1000`, identically in all 4 run records.
2. It is the only bar ticker besides ZZZT that is not a company. It has bars in every run on every trading day a stock has bars (124 / 123 / 123 days in RUN-2025A / B / C), 144,422 bars in total.
3. Its first bar of each run is near 1000 (998.67, 999.96, 1002.95); its level ranges from 755.19 to 1483.31, unlike any stock.
4. It behaves like a cap-weighted aggregate. On minutes where every listed constituent has a bar, `k = INDEX close / Σ(close × shares as of that date)` is almost constant within a day: median within-day coefficient of variation 0.19% / 0.22% / 0.26% (RUN-2025A / B / C). The INDEX volume is the sum of constituent volumes to within a median of 0.2% / 0.004% / 0.005%. See `output/index_check.csv`.

The small volume gap in RUN-2025A (index volume slightly above the sum) suggests some constituent bars in that run have lower volume than the index counted. That is for the cleaning/validity owner to look at.

## 5. Results on the pack

| Source | Rows | Resolved | Deferred (`NO_DATE`) | `UNKNOWN_SYMBOL` |
|---|---|---|---|---|
| bars_1m.parquet | 4,276,175 | 4,275,358 | 425 | 392 (ZZZT, `ticker_not_in_reference`) |
| vendor_daily.csv | 10,831 | 10,831 | 0 | 0 |
| events.json | 62 | 59 | 0 | 3 (2 `before_listing`, 1 `on_or_after_delisting`) |

Checks that came back clean (0 bars each): ORBT on or after 2025-03-17, ORBX before 2025-03-17, YARL on or after 2025-04-30, CELK before 2025-03-03, DOVV before 2025-05-12. No bar ticker needed case or whitespace normalisation. The same holds for the vendor file (ORBT up to 2025-03-14, ORBX from 2025-03-17).

The 425 `NO_DATE` bars are the timestamp stage's to reject: 159 `31/03/2025 10:15`, 151 `2025-02-30 10:00:00`, 115 `not-a-time`. The 260 RUN-TEST bars (all BELX) resolve fine here; they belong to `UNKNOWN_RUN`.

### Unresolved cases

| Case | Count | Status |
|---|---|---|
| ZZZT bars in RUN-2025A on 2025-03-17 | 392 (390 after dedup) | Rejected `UNKNOWN_SYMBOL`. Origin unknown; frozen values copied from ARVT's opening close |
| Events for CELK and DOVV before listing, YARL after delisting | 3 | Rejected `UNKNOWN_SYMBOL`. They may be data-entry errors in the event feed; no bars are affected |
| Bars with an unparseable `ts` but a known ticker | 425 | Deferred to the timestamp stage (`MALFORMED_TIMESTAMP`) |

## 6. Interface for the pipeline (hand-off to Nada)

```python
from cleaning import symbols as sym

ref = sym.build_reference("data/symbols.csv", "data/symbol_history.csv", "data/sim_runs.json")
ref.master        # 30 rows, one per security_id (end-of-window values)
ref.dim_symbol    # Type-2 dim, 35 rows incl. the INDEX row
ref.findings_frame()  # data-quality findings table

accepted, rejects = sym.resolve_frame(
    bars,                         # after dedup and time normalisation
    ref.dim_symbol,
    source_file="bars_1m.parquet",
    ticker_col="ticker",          # raw ticker
    date_col="trading_date",      # exchange-local date (naive, NaT if unknown)
    row_col="source_row",         # provenance; 0-based position if absent
)
```

Input: any table with a raw ticker, an exchange-local trading date, and a source row. Bars, `vendor_daily.csv` and `events.json` all work.

`accepted` keeps every input column and adds `ticker_as_traded`, `security_id`, `symbol_sk`, `sector` (valid on that date), `is_index`, `shares_outstanding` (valid on that date), and `symbol_status` (`RESOLVED` or `NO_DATE`).

`rejects` has `source_file, source_row, reject_reason (= UNKNOWN_SYMBOL), reject_detail, raw_payload (JSON)`, ready to append to the shared rejects table.

`len(accepted) + len(rejects) == len(input)`: nothing is dropped silently.

Order in the pipeline: parse and normalise `ts`, derive `trading_date`, deduplicate (`DUPLICATE_BAR` first), then `resolve_frame`, then reject `NO_DATE` rows as `MALFORMED_TIMESTAMP` if the timestamp stage has not already done it.

Resolution of 4.3M bars takes a few seconds: the interval join runs on the few thousand distinct (ticker, date) pairs, and the result is merged back to the bars.

## 7. How to run

```bash
cd M1
pip install pandas pyarrow pytest
python -m pytest tests -q                                   # 19 tests, no dataset needed
python profiling/profile_symbols.py --data ../data/marketsim-pack-v1   # writes output/
```

Outputs: `output/symbol_master.csv`, `output/dim_symbol.csv`, `output/dq_findings_reference.csv`, `output/symbol_rejects.csv`, `output/symbol_resolution_summary.csv`, `output/index_check.csv`, `output/profile_symbols_output.txt`.
