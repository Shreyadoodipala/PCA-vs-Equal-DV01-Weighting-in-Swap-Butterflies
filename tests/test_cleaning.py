"""Unit tests for ``src/cleaning.py``.

The tests build small, synthetic long-format frames in memory so they are fast
and deterministic and never read the real Excel workbook. Dates are chosen to be
genuine SOFR business days (verified against the QuantLib calendar the module
uses) so business-day logic is exercised honestly.
"""
import datetime as dt

import numpy as np
import openpyxl
import pandas as pd
import pytest


# --------------------------------------------------------------------------- #
# _is_ticker
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "text,expected",
    [
        ("USSWAP2 Curncy", True),
        ("SOFRRATE Index", True),
        ("plain string", False),
        ("", False),
        (None, False),
        (123, False),
        (1.5, False),
    ],
)
def test_is_ticker(clean, text, expected):
    assert clean._is_ticker(text) is expected


# --------------------------------------------------------------------------- #
# _read_sheet  (built against an in-memory openpyxl worksheet)
# --------------------------------------------------------------------------- #
def _make_sheet(rows):
    wb = openpyxl.Workbook()
    ws = wb.active
    for r in rows:
        ws.append(list(r))
    return ws


def test_read_sheet_extracts_ticker_blocks(clean):
    """Two side-by-side blocks, each a (date, value) pair of columns."""
    t1, t2 = "US0003M Index", "USSWAP2 Curncy"
    rows = [
        (t1, None, t2, None),                               # header row
        (dt.datetime(2024, 1, 8), 5.10, dt.datetime(2024, 1, 8), 5.20),
        (dt.datetime(2024, 1, 9), 5.11, dt.datetime(2024, 1, 9), 5.21),
    ]
    recs = clean._read_sheet(_make_sheet(rows))

    assert len(recs) == 4
    df = pd.DataFrame(recs)
    assert set(df["ticker"]) == {t1, t2}
    assert df["value"].tolist() == [5.10, 5.11, 5.20, 5.21]
    assert df["date"].iloc[0] == dt.date(2024, 1, 8)
    assert all(isinstance(v, float) for v in df["value"])


def test_read_sheet_skips_blank_and_nonnumeric(clean):
    """A value of None (short series) or a non-numeric cell is dropped."""
    t1 = "US0003M Index"
    rows = [
        (t1, None),
        (dt.datetime(2024, 1, 8), 5.10),
        (dt.datetime(2024, 1, 9), None),          # blank below a shorter series
        (dt.datetime(2024, 1, 10), "n/a"),        # non-numeric
        (dt.datetime(2024, 1, 11), 5.13),
    ]
    recs = clean._read_sheet(_make_sheet(rows))
    assert [r["value"] for r in recs] == [5.10, 5.13]


# --------------------------------------------------------------------------- #
# excel_to_long_csv  (round-trip through a real .xlsx on a temp path)
# --------------------------------------------------------------------------- #
def test_excel_to_long_csv_roundtrip(clean, tmp_path):
    wb = openpyxl.Workbook()
    # The module reads sheets named exactly "LIBOR" and "SOFR".
    libor = wb.active
    libor.title = "LIBOR"
    libor.append(["US0003M Index", None])
    libor.append([dt.datetime(2024, 1, 8), 5.30])
    libor.append([dt.datetime(2024, 1, 9), 5.31])

    sofr = wb.create_sheet("SOFR")
    sofr.append(["SOFRRATE Index", None])
    sofr.append([dt.datetime(2024, 1, 8), 5.00])

    path = tmp_path / "book.xlsx"
    wb.save(path)

    raw, summary = clean.excel_to_long_csv(path)

    assert len(raw) == 3
    assert pd.api.types.is_datetime64_any_dtype(raw["date"])
    assert set(summary["ticker"]) == {"US0003M Index", "SOFRRATE Index"}

    libor_row = summary.set_index("ticker").loc["US0003M Index"]
    assert libor_row["n_quotes"] == 2
    assert libor_row["min_pct"] == 5.30
    assert libor_row["max_pct"] == 5.31

    sofr_row = summary.loc["SOFRRATE Index"]
    assert sofr_row["n_quotes"] == 1
    assert sofr_row["min_pct"] == 5.00
    assert sofr_row["max_pct"] == 5.00


# --------------------------------------------------------------------------- #
# _is_business_day
# --------------------------------------------------------------------------- #
def test_is_business_day(clean):
    assert clean._is_business_day(pd.Timestamp("2024-01-08"), "SOFR")   # Monday
    assert not clean._is_business_day(pd.Timestamp("2024-01-06"), "SOFR")  # Saturday
    # US Independence Day is a holiday on the US government-bond calendar.
    assert not clean._is_business_day(pd.Timestamp("2024-07-04"), "SOFR")


# --------------------------------------------------------------------------- #
# long_to_wide_pivot
# --------------------------------------------------------------------------- #
def test_long_to_wide_pivot_shape_and_order(clean, sofr_raw):
    wide = clean.long_to_wide_pivot(sofr_raw, "SOFR")
    expected_cols = clean.REQUIRED["SOFR"] + clean.OPTIONAL["SOFR"]
    assert list(wide.columns) == expected_cols
    assert wide.index.name == "Date"
    # Values are carried through unchanged (still in percent at this stage).
    assert wide["1M"].iloc[0] == pytest.approx(5.0)


def test_long_to_wide_pivot_duplicate_last_wins(clean, sofr_raw):
    """When a (ticker, date) is quoted twice, the last value is kept."""
    d = pd.Timestamp("2024-01-08")
    tkr = clean.TICKERS["SOFR"]["1M"]
    dup = pd.DataFrame([{"ticker": tkr, "date": d, "value": 9.99}])
    raw = pd.concat([sofr_raw, dup], ignore_index=True)
    wide = clean.long_to_wide_pivot(raw, "SOFR")
    assert wide.at[d, "1M"] == pytest.approx(9.99)


def test_long_to_wide_pivot_missing_required_raises(clean, sofr_raw):
    """Dropping a required tenor entirely should raise a clear ValueError."""
    tkr = clean.TICKERS["SOFR"]["1M"]
    raw = sofr_raw[sofr_raw["ticker"] != tkr]
    with pytest.raises(ValueError, match="required tenors"):
        clean.long_to_wide_pivot(raw, "SOFR")


# --------------------------------------------------------------------------- #
# date_status
# --------------------------------------------------------------------------- #
def test_date_status_all_ready(clean, sofr_raw, sofr_dates):
    wide = clean.long_to_wide_pivot(sofr_raw, "SOFR")
    status = clean.date_status(wide, "SOFR")
    ready = status[status["status"] == "ready"]
    assert len(ready) == len(sofr_dates)
    assert (status["curve"] == "SOFR").all()
    # First ready date has no prior ready date -> bdays_since_prev is NA.
    assert pd.isna(status.iloc[0]["bdays_since_prev"])
    assert status.iloc[1]["bdays_since_prev"] == 1


def test_date_status_missing_quote(clean, sofr_raw):
    """Removing one required quote on one day flags that day as missing_quote."""
    tkr = clean.TICKERS["SOFR"]["3M"]
    drop_day = pd.Timestamp("2024-01-10")
    raw = sofr_raw[~((sofr_raw["ticker"] == tkr) & (sofr_raw["date"] == drop_day))]
    wide = clean.long_to_wide_pivot(raw, "SOFR")
    status = clean.date_status(wide, "SOFR").set_index("date")
    assert status.loc[drop_day, "status"] == "missing_quote"
    assert "3M" in status.loc[drop_day, "missing"]


def test_date_status_unchanged_curve(clean, sofr_raw):
    """Repeating the previous day's quotes exactly marks the day unchanged_curve."""
    day0 = pd.Timestamp("2024-01-08")
    day1 = pd.Timestamp("2024-01-09")
    # Overwrite day1 with day0's values for every required tenor.
    raw = sofr_raw.copy()
    for t in clean.REQUIRED["SOFR"]:
        tkr = clean.TICKERS["SOFR"][t]
        v0 = raw[(raw["ticker"] == tkr) & (raw["date"] == day0)]["value"].iloc[0]
        mask = (raw["ticker"] == tkr) & (raw["date"] == day1)
        raw.loc[mask, "value"] = v0
    wide = clean.long_to_wide_pivot(raw, "SOFR")
    status = clean.date_status(wide, "SOFR").set_index("date")
    assert status.loc[day1, "status"] == "unchanged_curve"


def test_date_status_non_business_day(clean):
    """A date carrying quotes that the calendar rejects (MLK Day, a Monday
    holiday) is classified non_business_day. The pivot only keeps off-calendar
    dates when they are actually quoted, so the quote must be present."""
    days = [dt.date(2024, 1, 12), dt.date(2024, 1, 15), dt.date(2024, 1, 16)]
    rows = []
    for i, t in enumerate(clean.REQUIRED["SOFR"]):
        tkr = clean.TICKERS["SOFR"][t]
        for j, d in enumerate(days):
            rows.append({"ticker": tkr, "date": pd.Timestamp(d), "value": 5.0 + 0.01 * i + 0.01 * j})
    raw = pd.DataFrame(rows)
    wide = clean.long_to_wide_pivot(raw, "SOFR")
    status = clean.date_status(wide, "SOFR").set_index("date")
    assert status.loc[pd.Timestamp("2024-01-15"), "status"] == "non_business_day"


# --------------------------------------------------------------------------- #
# curve_inputs
# --------------------------------------------------------------------------- #
def test_curve_inputs_scales_and_filters(clean, sofr_raw, sofr_dates):
    wide = clean.long_to_wide_pivot(sofr_raw, "SOFR")
    status = clean.date_status(wide, "SOFR")
    inputs = clean.curve_inputs(wide, status, "SOFR")
    assert len(inputs) == len(sofr_dates)           # all ready here
    # Percent -> decimal.
    assert inputs["1M"].iloc[0] == pytest.approx(0.05)
    assert inputs.to_numpy().max() < 1.0


def test_curve_inputs_excludes_non_ready(clean, sofr_raw):
    tkr = clean.TICKERS["SOFR"]["3M"]
    drop_day = pd.Timestamp("2024-01-10")
    raw = sofr_raw[~((sofr_raw["ticker"] == tkr) & (sofr_raw["date"] == drop_day))]
    wide = clean.long_to_wide_pivot(raw, "SOFR")
    status = clean.date_status(wide, "SOFR")
    inputs = clean.curve_inputs(wide, status, "SOFR")
    assert drop_day not in inputs.index


# --------------------------------------------------------------------------- #
# tenor_coverage
# --------------------------------------------------------------------------- #
def test_tenor_coverage_counts_missing(clean, sofr_raw):
    tkr = clean.TICKERS["SOFR"]["3M"]
    drop_day = pd.Timestamp("2024-01-10")
    raw = sofr_raw[~((sofr_raw["ticker"] == tkr) & (sofr_raw["date"] == drop_day))]
    wide = clean.long_to_wide_pivot(raw, "SOFR")
    status = clean.date_status(wide, "SOFR")
    cov = clean.tenor_coverage(wide, status, "SOFR").set_index("tenor")

    assert cov.loc["3M", "missing_bdays"] == 1
    # 3M was the only thing missing that day, so it is the sole blocker.
    assert cov.loc["3M", "sole_blocker_days"] == 1
    assert cov.loc["3M", "role"] == "required"
    assert cov.loc["1M", "missing_bdays"] == 0


# --------------------------------------------------------------------------- #
# quote_flags
# --------------------------------------------------------------------------- #
def test_quote_flags_out_of_range(clean, sofr_raw):
    tkr = clean.TICKERS["SOFR"]["1M"]
    bad_day = pd.Timestamp("2024-01-09")
    raw = sofr_raw.copy()
    raw.loc[(raw["ticker"] == tkr) & (raw["date"] == bad_day), "value"] = 99.0
    wide = clean.long_to_wide_pivot(raw, "SOFR")
    status = clean.date_status(wide, "SOFR")
    flags = clean.quote_flags(raw, wide, status, "SOFR")
    oor = flags[flags["flag"] == "out_of_range"]
    assert (oor["date"] == bad_day).any()
    assert (oor["tenor"] == "1M").any()


def test_quote_flags_conflicting_duplicate(clean, sofr_raw):
    tkr = clean.TICKERS["SOFR"]["1M"]
    d = pd.Timestamp("2024-01-08")
    dup = pd.DataFrame([{"ticker": tkr, "date": d, "value": 5.5}])  # differs from the 5.0 already there
    raw = pd.concat([sofr_raw, dup], ignore_index=True)
    wide = clean.long_to_wide_pivot(raw, "SOFR")
    status = clean.date_status(wide, "SOFR")
    flags = clean.quote_flags(raw, wide, status, "SOFR")
    dups = flags[flags["flag"] == "conflicting_duplicate"]
    assert (dups["date"] == d).any()


def test_quote_flags_stale(clean, sofr_raw):
    """Hold the 1M quote identical across the whole 5-day run -> stale (>= STALE_DAYS)."""
    tkr = clean.TICKERS["SOFR"]["1M"]
    raw = sofr_raw.copy()
    raw.loc[raw["ticker"] == tkr, "value"] = 5.0
    wide = clean.long_to_wide_pivot(raw, "SOFR")
    status = clean.date_status(wide, "SOFR")
    flags = clean.quote_flags(raw, wide, status, "SOFR")
    stale = flags[(flags["flag"] == "stale") & (flags["tenor"] == "1M")]
    assert len(stale) == 1
    assert "business days" in stale.iloc[0]["detail"]


def test_quote_flags_empty_when_clean(clean, sofr_raw):
    """Well-behaved data with small, steady moves produces no flags."""
    wide = clean.long_to_wide_pivot(sofr_raw, "SOFR")
    status = clean.date_status(wide, "SOFR")
    flags = clean.quote_flags(sofr_raw, wide, status, "SOFR")
    assert list(flags.columns) == ["curve", "tenor", "date", "flag", "value_pct", "detail"]
    assert flags.empty


# --------------------------------------------------------------------------- #
# libor_sofr_spread
# --------------------------------------------------------------------------- #
def test_libor_sofr_spread(clean):
    dates = pd.to_datetime(["2024-01-08", "2024-01-09"])
    cols = clean.Y_SWAPS
    libor = pd.DataFrame(0.055, index=dates, columns=cols)
    sofr = pd.DataFrame(0.050, index=dates, columns=cols)
    spread = clean.libor_sofr_spread({"LIBOR": libor, "SOFR": sofr})
    # (0.055 - 0.050) * 1e4 = 50 bp on every cell.
    assert np.allclose(spread.to_numpy(), 50.0)
    assert list(spread.index) == list(dates)


def test_libor_sofr_spread_intersection_only(clean):
    cols = clean.Y_SWAPS
    libor = pd.DataFrame(0.055, index=pd.to_datetime(["2024-01-08", "2024-01-09"]), columns=cols)
    sofr = pd.DataFrame(0.050, index=pd.to_datetime(["2024-01-09", "2024-01-10"]), columns=cols)
    spread = clean.libor_sofr_spread({"LIBOR": libor, "SOFR": sofr})
    assert list(spread.index) == [pd.Timestamp("2024-01-09")]
