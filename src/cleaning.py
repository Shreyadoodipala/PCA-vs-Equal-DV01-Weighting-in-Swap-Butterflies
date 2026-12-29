import datetime as dt
from pathlib import Path
import pandas as pd
import openpyxl
import QuantLib as ql

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
SHEETS = ["LIBOR", "SOFR"]

# -------- STEP 1: Read from Excel sheets --------
def _is_ticker(text):
    return isinstance(text, str) and ("Curncy" in text or "Index" in text)

def _read_sheet(ws):
    """Each ticker sits in the header row; under it are its own date column and,
    one column to the right, its value column."""
    rows = list(ws.iter_rows(values_only=True))
    header_row = next(i for i, r in enumerate(rows[:3]) if any(_is_ticker(c) for c in r))
    records = []
    for col, ticker in enumerate(rows[header_row]):
        if not _is_ticker(ticker):
            continue
        for r in rows[header_row + 1:]:
            if col + 1 >= len(r):
                continue
            date, value = r[col], r[col + 1]
            if not isinstance(date, dt.datetime) or value is None:
                continue                            # blank rows below a shorter series
            if isinstance(value, (int, float)):
                records.append({"ticker": ticker, "date": date.date(), "value": float(value)})
    return records

def excel_to_long_csv(xlsx_path):
    """Read every ticker block, repair date-formatted numbers.
    Returns (raw, repairs, summary):
      raw      one row per (ticker, date, value)
      summary  start, end, count, min and max per ticker"""
    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    records = []
    for name in SHEETS:
        rec = _read_sheet(wb[name])
        records += rec
    raw = pd.DataFrame(records)
    raw["date"] = pd.to_datetime(raw["date"])
    summary = (raw.groupby("ticker")
                  .agg(start=("date", "min"), end=("date", "max"), n_quotes=("value", "size"),
                       min_pct=("value", "min"), max_pct=("value", "max"))
                  .reset_index())
    return raw, summary

# -------- STEP 2: Pivot to wide --------
# Tenor label -> Bloomberg ticker
LIBOR_TICKERS = {"ON": "US00O/N Index", "1M": "US0001M Index", "3M": "US0003M Index",
                 "6M": "US0006M Index", "12M": "US0012M Index",
                 **{f"{t}Y": f"USSWAP{t} Curncy" for t in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15]}}
SOFR_TICKERS = {"ON": "SOFRRATE Index", "1M": "USOSFRA Curncy", "3M": "USOSFRC Curncy",
                "6M": "USOSFRF Curncy", "9M": "USOSFRI Curncy",
                **{f"{t}Y": f"USOSFR{t} Curncy" for t in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15]}}
TICKERS = {"LIBOR": LIBOR_TICKERS, "SOFR": SOFR_TICKERS}

Y_SWAPS = [f"{t}Y" for t in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12]]
REQUIRED = {"LIBOR": ["3M"] + Y_SWAPS,
            "SOFR": ["1M", "3M", "6M", "9M"] + Y_SWAPS}
OPTIONAL = {"LIBOR": ["6M", "12M"],          
            "SOFR": []}

def long_to_wide_pivot(raw, curve):
    """One row per date, one column per tenor (REQUIRED then OPTIONAL), in percent.
    The index holds every business day in the sample plus any other date that has a
    quote, so missing days show up as empty rows. If a date is quoted twice, the last wins."""
    tickers = TICKERS[curve]
    absent = [t for t in REQUIRED[curve] if tickers[t] not in set(raw["ticker"])]
    if absent:
        raise ValueError(f"{curve}: no data for required tenors {absent}")
    tenors = REQUIRED[curve] + OPTIONAL[curve]
    wide = (raw.drop_duplicates(["ticker", "date"], keep="last")
               .pivot(index="date", columns="ticker", values="value")
               .reindex(columns=[tickers[t] for t in tenors])
               .set_axis(tenors, axis=1))
    quoted = wide.index[wide[REQUIRED[curve]].notna().any(axis=1)]
    wide = wide.loc[quoted.min():quoted.max()].dropna(how="all")
    days = pd.date_range(quoted.min(), quoted.max(), freq="B")
    days = days[[_is_business_day(d, curve) for d in days]]
    return wide.reindex(wide.index.union(days)).rename_axis("Date")

# -------- STEP 3: Curve-usable data and Diagnostics --------
# Quality-check thresholds. Flagged quotes are reported, never changed.
MIN_PCT, MAX_PCT = -1.0, 25.0   # plausible range for a rate, in percent
ISOLATED_BP = 10                # daily move vs the median move of the 4 nearest swap tenors
REVERSAL_BP = 25                # daily move that is at least 80% undone the next day
STALE_DAYS = 5                  # consecutive business days with an identical quote

# LIBOR has no fixing on London holidays, and QuantLib then refuses to bootstrap the 3M deposit.
_US = ql.UnitedStates(ql.UnitedStates.GovernmentBond)
CALENDARS = {"LIBOR": ql.JointCalendar(_US, ql.UnitedKingdom()), "SOFR": _US}

def _is_business_day(d, curve):
    return CALENDARS[curve].isBusinessDay(ql.Date(d.day, d.month, d.year))

def date_status(wide, curve):
    """Decide which dates can be bootstrapped. Nothing is filled or interpolated: a filled
    quote is a false zero move in the PCA and in the daily P&L.
      status            ready | non_business_day | missing_quote | unchanged_curve
                        (unchanged_curve: every required quote equals the previous business day's, i.e. the source padded the day)
      missing           required tenors without a quote
      bdays_since_prev  business days since the previous ready date; above 1, the change since then is a multi-day move"""
    req = wide[REQUIRED[curve]]
    bday = pd.Series([_is_business_day(d, curve) for d in wide.index], index=wide.index)
    unchanged = (req[bday] == req[bday].shift()).all(axis=1).reindex(wide.index, fill_value=False)

    out = pd.DataFrame({"curve": curve, "status": "ready"}, index=wide.index)
    out.loc[unchanged, "status"] = "unchanged_curve"
    out.loc[req.isna().any(axis=1), "status"] = "missing_quote"
    out.loc[~bday, "status"] = "non_business_day"
    out["missing"] = [" ".join(req.columns[m]) for m in req.isna().to_numpy()]
    out["bdays_since_prev"] = bday.cumsum()[out["status"] == "ready"].diff()
    out["bdays_since_prev"] = out["bdays_since_prev"].astype("Int64")
    return out.rename_axis("date").reset_index()

def curve_inputs(wide, status, curve):
    """Bootstrappable dates only, rates as decimals (0.0525), ready for ql.SimpleQuote.
    REQUIRED columns have no gaps; OPTIONAL columns may."""
    ready = status.loc[status["status"] == "ready", "date"]
    return (wide.loc[ready] / 100).round(10)

def tenor_coverage(wide, status, curve):
    """Per tenor: business days missing, and sole_blocker_days, the days lost only because
    of this tenor (what dropping it from REQUIRED would recover)."""
    bday = status[status["status"] != "non_business_day"]
    missing = bday["missing"].str.split()
    q = wide.loc[bday["date"]]
    return pd.DataFrame([{
        "ticker": TICKERS[curve][t], "curve": curve, "tenor": t,
        "role": "required" if t in REQUIRED[curve] else "optional",
        "missing_bdays": int(q[t].isna().sum()),
        "sole_blocker_days": int(sum(m == [t] for m in missing)),
        "max_abs_move_bp": round(q[t].dropna().diff().abs().max() * 100, 2),
    } for t in wide.columns])

def quote_flags(raw, wide, status, curve):
    """Suspicious quotes to review by hand, one row per finding:
      conflicting_duplicate  same date quoted twice with different values
      out_of_range           outside MIN_PCT..MAX_PCT
      isolated_move          a swap tenor moved ISOLATED_BP away from its neighbours
      reversal               a move over REVERSAL_BP that was undone the next day
      stale                  same quote for STALE_DAYS or more; dated at the start of the run"""
    flags = []
    def add(flag, tenor, dates, detail):
        for d in dates:
            flags.append({"curve": curve, "tenor": tenor, "date": d, "flag": flag,
                          "value_pct": wide.at[d, tenor] if d in wide.index else None,
                          "detail": detail[d]})

    bdays = status.loc[status["status"] != "non_business_day", "date"]
    q = wide.loc[bdays].dropna(how="all")
    move = q.diff() * 100                                        # bp
    for t in wide.columns:
        dup = raw[raw["ticker"] == TICKERS[curve][t]].groupby("date")["value"].agg(["nunique", list])
        dup = dup.loc[dup["nunique"] > 1, "list"]
        add("conflicting_duplicate", t, dup.index, dup.astype(str))

        bad = wide[t][(wide[t] < MIN_PCT) | (wide[t] > MAX_PCT)]
        add("out_of_range", t, bad.index, bad.map("{:.4f}%".format))

        m, back = move[t], move[t].shift(-1)
        hit = m[(m.abs() > REVERSAL_BP) & ((m + back).abs() < 0.2 * m.abs())]
        add("reversal", t, hit.index, hit.map("{:+.1f}bp, then undone".format))

        if t in Y_SWAPS:
            near = sorted((s for s in Y_SWAPS if s != t), key=lambda s: abs(int(s[:-1]) - int(t[:-1])))[:4]
            gap = m - move[near].median(axis=1)
            gap = gap[gap.abs() > ISOLATED_BP]
            add("isolated_move", t, gap.index, gap.map("{:+.1f}bp vs neighbours".format))

        s = q[t].dropna()
        run = s.groupby((s != s.shift()).cumsum())
        runs = pd.Series(run.size().to_numpy(), index=run.apply(lambda x: x.index[0]).to_numpy())
        runs = runs[runs >= STALE_DAYS]
        add("stale", t, runs.index, runs.map("{} business days".format))
    return pd.DataFrame(flags, columns=["curve", "tenor", "date", "flag", "value_pct", "detail"])

def libor_sofr_spread(inputs):
    """LIBOR minus SOFR par swap rate in bp on dates when both curves are ready, for choosing
    the switch date. Quoted rates: the two legs' payment frequency and day count differ."""
    libor, sofr = inputs["LIBOR"][Y_SWAPS], inputs["SOFR"][Y_SWAPS]
    both = libor.index.intersection(sofr.index)
    return ((libor.loc[both] - sofr.loc[both]) * 1e4).round(3)

if __name__ == "__main__":
    raw, summary = excel_to_long_csv(RAW / "raw_swap_data.xlsx")
    raw.to_csv(RAW / "swap_data_long.csv", index = False)
    
    inputs, statuses, coverage, flags = {}, [], [], []
    for curve in SHEETS:
        wide = long_to_wide_pivot(raw, curve)
        status = date_status(wide, curve)
        inputs[curve] = curve_inputs(wide, status, curve)
        inputs[curve].to_csv(PROCESSED / f"curve_inputs_{curve.lower()}.csv")
        statuses.append(status)
        coverage.append(tenor_coverage(wide, status, curve))
        flags.append(quote_flags(raw, wide, status, curve))

        idx = inputs[curve].index
        span = f"{idx.min():%Y-%m-%d} to {idx.max():%Y-%m-%d}" if len(idx) else "none"
        print(f"{curve}: {len(idx)} ready dates ({span}), {len(flags[-1])} flags")
        print("   " + ", ".join(f"{k} {v}" for k, v in status["status"].value_counts().items()))

    summary = summary.merge(pd.concat(coverage), on="ticker", how="left")
    counts = ["missing_bdays", "sole_blocker_days"]
    summary[counts] = summary[counts].astype("Int64")       # tickers outside the curves are blank
    summary.to_csv(PROCESSED / "swap_data_summary.csv", index = False)
    pd.concat(statuses).to_csv(PROCESSED / "date_status.csv", index = False)
    pd.concat(flags).to_csv(PROCESSED / "quote_flags.csv", index = False)
    libor_sofr_spread(inputs).to_csv(PROCESSED / "libor_sofr_spread.csv")