# %% [markdown]
# # Profiling: reference data and symbol resolution
#
# Owner: Ruba. Run from the `M1/` folder:
#
# ```
# python profiling/profile_symbols.py --data <path to marketsim-pack-v1>
# ```
#
# The file uses `# %%` cells, so VS Code / Jupytext opens it as a notebook.
# It profiles `symbols.csv` and `symbol_history.csv`, then every ticker in
# `bars_1m.parquet`, `vendor_daily.csv` and `events.json`, resolves them all
# with `cleaning.symbols`, confirms the index, and writes outputs to
# `output/`.

# %%
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from cleaning import symbols as sym  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=str(HERE.parent / "data" / "marketsim-pack-v1"))
ap.add_argument("--out", default=str(HERE / "output"))
args, _ = ap.parse_known_args()
DATA, OUT = Path(args.data), Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)


def h(title):
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


# %% [markdown]
# ## 1. Reference files, read with explicit types, profiled before any fix

# %%
symbols_raw = sym.load_symbols(DATA / "symbols.csv")
history_raw = sym.load_symbol_history(DATA / "symbol_history.csv")

h("symbols.csv")
print(f"rows={len(symbols_raw)}  unique security_id={symbols_raw.security_id.nunique()}  "
      f"unique ticker (raw)={symbols_raw.ticker.nunique()}  "
      f"unique ticker (upper/trim)={sym.normalise_ticker(symbols_raw.ticker).nunique()}")
print("null rate per column:\n", symbols_raw.isna().mean().round(3).to_string())
print("sectors:\n", symbols_raw.sector.value_counts().to_string())
print("duplicate security_id rows:\n",
      symbols_raw[symbols_raw.security_id.duplicated(keep=False)].to_string())
print("non-canonical tickers:\n",
      symbols_raw[symbols_raw.ticker != symbols_raw.ticker.str.strip().str.upper()].to_string())
print("sectors outside the allowed six:\n",
      symbols_raw[~symbols_raw.sector.isin(sym.ALLOWED_SECTORS)].to_string())
print("listing_date range:", symbols_raw.listing_date.min().date(), "to", symbols_raw.listing_date.max().date())
print("listed inside the 2025-01-02..2025-06-30 window:\n",
      symbols_raw[symbols_raw.listing_date >= "2025-01-02"][["security_id", "ticker", "listing_date"]].to_string())
print("delisted:\n", symbols_raw[symbols_raw.delisting_date.notna()][["security_id", "ticker", "delisting_date"]].to_string())

h("symbol_history.csv")
print(history_raw.to_string())

# %% [markdown]
# ## 2. Clean master + Type-2 dim_symbol

# %%
ref = sym.build_reference(DATA / "symbols.csv", DATA / "symbol_history.csv", DATA / "sim_runs.json")
h("data-quality findings in the reference files")
print(ref.findings_frame()[["key", "problem", "decision"]].to_string())
h("dim_symbol: securities with more than one version")
multi = ref.dim_symbol[ref.dim_symbol.duplicated("security_id", keep=False)]
print(multi[["security_id", "ticker", "sector", "shares_outstanding", "valid_from", "valid_to"]].to_string())
print(f"\nmaster rows={len(ref.master)}  dim_symbol rows={len(ref.dim_symbol)}")

# %% [markdown]
# ## 3. Tickers in the minute bars
#
# Symbol resolution needs the bar's **exchange-local trading date**. The
# time-convention stage owns the real normalisation; this cell uses a
# provisional rule that matches what profiling shows:
#
# * RUN-2025A / RUN-2025C / RUN-TEST: `YYYY-MM-DD HH:MM:SS`, naive local
#   (received_at - ts is 4 h in EDT and 5 h in EST),
# * RUN-2025B: `YYYY-MM-DDTHH:MM:SSZ`, UTC (received_at - ts is ~0),
# * anything else (`31/03/2025 10:15`, `2025-02-30 ...`, `not-a-time`)
#   gets no date here, and is left for the timestamp stage.

# %%
def provisional_trading_date(ts: pd.Series) -> pd.Series:
    s = ts.astype("string")
    is_utc = s.str.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z").fillna(False)
    is_loc = s.str.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}").fillna(False)
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    loc = pd.to_datetime(s[is_loc], format="%Y-%m-%d %H:%M:%S", errors="coerce")
    out[is_loc] = loc
    utc = pd.to_datetime(s[is_utc], format="%Y-%m-%dT%H:%M:%SZ", errors="coerce", utc=True)
    out[is_utc] = utc.dt.tz_convert(sym.EXCHANGE_TZ).dt.tz_localize(None)
    return out.dt.normalize()


bars = pd.read_parquet(DATA / "bars_1m.parquet")
bars["source_row"] = range(len(bars))  # 0-based row position in bars_1m.parquet
bars["trading_date"] = provisional_trading_date(bars["ts"])

h("bars_1m.parquet: distinct tickers")
known = set(ref.dim_symbol.ticker)
tick = (bars.groupby("ticker")
        .agg(bars=("ts", "size"), runs=("run_id", "nunique"),
             first_day=("trading_date", "min"), last_day=("trading_date", "max"),
             days=("trading_date", "nunique"))
        .assign(in_reference=lambda d: d.index.isin(known)))
print(tick.sort_values("bars", ascending=False).to_string())
print(f"\n{bars.ticker.nunique()} distinct tickers, {len(bars):,} bars, "
      f"{bars.trading_date.isna().sum()} bars with no provisional date")
print("tickers that are not upper-case/trimmed:",
      int((bars.ticker != bars.ticker.str.strip().str.upper()).sum()))

# %% [markdown]
# ## 4. Resolve every bar as of its date

# %%
accepted, rejects_bars = sym.resolve_frame(bars, ref.dim_symbol, source_file="bars_1m.parquet")
h("bar resolution outcome")
print(accepted.symbol_status.value_counts().to_string())
print("rejects by detail / run / ticker:\n",
      rejects_bars.assign(run=rejects_bars.raw_payload.map(lambda p: json.loads(p)["run_id"]),
                          ticker=rejects_bars.raw_payload.map(lambda p: json.loads(p)["ticker"]))
      .groupby(["reject_detail", "run", "ticker"]).size().to_string())

# Rename and listing checks
h("rename and listing-window checks")
for t, cond, label in [
    ("ORBT", lambda d: d >= "2025-03-17", "ORBT on/after rename 2025-03-17"),
    ("ORBX", lambda d: d < "2025-03-17", "ORBX before rename"),
    ("YARL", lambda d: d >= "2025-04-30", "YARL on/after delisting 2025-04-30"),
    ("CELK", lambda d: d < "2025-03-03", "CELK before listing 2025-03-03"),
    ("DOVV", lambda d: d < "2025-05-12", "DOVV before listing 2025-05-12"),
]:
    g = bars[bars.ticker == t]
    print(f"{label:40s} {int(cond(g.trading_date).sum()):>6} bars   "
          f"(ticker seen {g.trading_date.min().date()} .. {g.trading_date.max().date()})")

z = bars[bars.ticker == "ZZZT"]
print("\nZZZT profile:", len(z), "bars, runs", z.run_id.unique().tolist(), "days",
      z.trading_date.dt.date.unique().tolist(), "distinct ts", z.ts.nunique())
print(" distinct OHLCV values:", z[["open", "high", "low", "close", "volume"]].nunique().to_dict())
same_day = bars[(bars.run_id == "RUN-2025A") & (bars.ts == "2025-03-17 09:30:00")]
print(" tickers with the same first close that day:",
      same_day[same_day.close == z.close.iloc[0]].ticker.tolist())

# %% [markdown]
# ## 5. The market index
#
# `INDEX` is the only bar ticker not in symbols.csv apart from `ZZZT`.
# sim_runs.json declares `universe.index.ticker = "INDEX"`, cap-weighted, base
# 1000. We confirm by (a) coverage: present in every run and every day,
# (b) volume equals the sum of constituent volumes, (c) its minute returns
# track a cap-weighted rebuild from constituents (close x shares valid that day).

# %%
h("index identification")
print("declared in sim_runs.json:", sym.index_ticker_from_sim_runs(DATA / "sim_runs.json"))
ib = accepted[accepted.is_index == True]  # noqa: E712
print("INDEX bars per run:", ib.groupby("run_id").size().to_dict())
print("INDEX trading days per run:", ib.groupby("run_id").trading_date.nunique().to_dict(),
      " vs max per stock:", accepted[accepted.is_index == False].groupby(["run_id", "ticker"])  # noqa: E712
      .trading_date.nunique().groupby("run_id").max().to_dict())
print("INDEX close range:", ib.close.min(), "to", ib.close.max(),
      " | first bar of each run:", ib.sort_values("ts").groupby("run_id").close.first().to_dict())
chk = sym.cap_weighted_check(accepted[accepted.symbol_status == "RESOLVED"])
print(chk.to_string())

# %% [markdown]
# ## 6. Vendor daily bars and events use tickers too

# %%
vendor = pd.read_csv(DATA / "vendor_daily.csv", dtype=str, keep_default_na=False, na_values=[""])
vendor["source_row"] = range(2, len(vendor) + 2)
vendor["trading_date"] = pd.to_datetime(vendor["date"], format="%Y-%m-%d", errors="coerce")
v_acc, rejects_vendor = sym.resolve_frame(vendor, ref.dim_symbol, source_file="vendor_daily.csv")
h("vendor_daily.csv resolution")
print(v_acc.symbol_status.value_counts().to_string(), "\nrejects:", len(rejects_vendor))

ev_raw = json.loads((DATA / "events.json").read_text())["events"]
events = pd.json_normalize(ev_raw)
events["source_row"] = range(len(events))  # 0-based position in the events array
t = pd.to_datetime(events["time"], utc=True, errors="coerce")
events["trading_date"] = t.dt.tz_convert(sym.EXCHANGE_TZ).dt.tz_localize(None).dt.normalize()
events = events.rename(columns={"security.ticker": "ticker"})
e_acc, rejects_events = sym.resolve_frame(events, ref.dim_symbol, source_file="events.json")
h("events.json resolution")
print(e_acc.symbol_status.value_counts().to_string())
print(rejects_events[["source_row", "reject_detail", "raw_payload"]].to_string())

# %% [markdown]
# ## 7. Write outputs

# %%
rejects = pd.concat([rejects_bars, rejects_vendor, rejects_events], ignore_index=True)
ref.master.to_csv(OUT / "symbol_master.csv", index=False)
ref.dim_symbol.to_csv(OUT / "dim_symbol.csv", index=False)
ref.findings_frame().to_csv(OUT / "dq_findings_reference.csv", index=False)
rejects.to_csv(OUT / "symbol_rejects.csv", index=False)
summary = (pd.concat([
    accepted.assign(source_file="bars_1m.parquet")[["source_file", "symbol_status"]],
    v_acc.assign(source_file="vendor_daily.csv")[["source_file", "symbol_status"]],
    e_acc.assign(source_file="events.json")[["source_file", "symbol_status"]],
    rejects.assign(symbol_status=lambda d: "UNKNOWN_SYMBOL:" + d.reject_detail)[["source_file", "symbol_status"]],
]).value_counts().rename("rows").reset_index().sort_values(["source_file", "symbol_status"]))
summary.to_csv(OUT / "symbol_resolution_summary.csv", index=False)
chk.to_csv(OUT / "index_check.csv", index=False)
h("summary")
print(summary.to_string(index=False))
print("\nwritten to", OUT)
