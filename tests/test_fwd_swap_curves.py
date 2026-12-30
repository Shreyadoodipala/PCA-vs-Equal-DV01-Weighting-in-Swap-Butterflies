"""Unit tests for ``src/fwd_swap_curves.py``.

These build small, synthetic quote frames in memory so the tests are fast and deterministic and never read the real data files. 
Quote dates are chosen to be genuine business days on the module's own QuantLib calendars (and the skip cases to be genuine non-business days), so the calendar logic is exercised honestly. 
The numeric assertions use QuantLib itself as the oracle: forward rates and DV01s are checked for internal consistency and plausible ranges rather than against hand-computed magic numbers.
"""
import datetime as dt

import numpy as np
import pandas as pd
import pytest
import QuantLib as ql

import fwd_swap_curves as f


# --------------------------------------------------------------------------- #
# synthetic quotes
# --------------------------------------------------------------------------- #
def _flat_quotes(dates, kind, level=0.04):
    """A flat (every tenor == level) decimal quote frame indexed by Date.

    Columns cover exactly the nodes the bootstrap needs for ``kind`` plus the
    5Y column ``load_quotes`` sanity-checks against.
    """
    tenors = list(dict.fromkeys(f.NODES[kind] + ["5Y"]))
    idx = pd.to_datetime(list(dates))
    return pd.DataFrame(level, index=idx, columns=tenors).rename_axis("Date")


BDAYS = ["2024-01-08", "2024-01-09", "2024-01-10"]  # Mon-Wed, business days both calendars


# --------------------------------------------------------------------------- #
# load_quotes
# --------------------------------------------------------------------------- #
def test_load_quotes_reads_decimals(tmp_path):
    df = pd.DataFrame(
        {"Date": ["2024-01-09", "2024-01-08"], "1Y": [0.041, 0.040], "5Y": [0.045, 0.044]}
    )
    path = tmp_path / "q.csv"
    df.to_csv(path, index=False)

    out = f.load_quotes(path)
    # Sorted ascending by date and indexed by a datetime Date.
    assert list(out.index) == [pd.Timestamp("2024-01-08"), pd.Timestamp("2024-01-09")]
    assert out["5Y"].iloc[0] == pytest.approx(0.044)
    assert pd.api.types.is_datetime64_any_dtype(out.index)


def test_load_quotes_percent_scaling(tmp_path):
    df = pd.DataFrame({"Date": ["2024-01-08"], "1Y": [4.0], "5Y": [4.5]})
    path = tmp_path / "pct.csv"
    df.to_csv(path, index=False)

    out = f.load_quotes(path, quoted_in_percent=True)
    assert out["5Y"].iloc[0] == pytest.approx(0.045)


def test_load_quotes_rejects_duplicate_dates(tmp_path):
    df = pd.DataFrame({"Date": ["2024-01-08", "2024-01-08"], "5Y": [0.045, 0.045]})
    path = tmp_path / "dup.csv"
    df.to_csv(path, index=False)
    with pytest.raises(ValueError, match="duplicate dates"):
        f.load_quotes(path)


def test_load_quotes_rejects_unscaled_percent(tmp_path):
    """Percent-magnitude numbers read as decimals push the 5Y median out of the
    plausible band and should raise, prompting ``quoted_in_percent=True``."""
    df = pd.DataFrame({"Date": ["2024-01-08"], "5Y": [4.5]})
    path = tmp_path / "bad.csv"
    df.to_csv(path, index=False)
    with pytest.raises(ValueError, match="quoted_in_percent"):
        f.load_quotes(path)


# --------------------------------------------------------------------------- #
# to_ql / to_pd round trip
# --------------------------------------------------------------------------- #
def test_to_ql_and_to_pd_roundtrip():
    d = pd.Timestamp("2024-01-08")
    q = f.to_ql(d)
    assert (q.dayOfMonth(), q.month(), q.year()) == (8, 1, 2024)
    assert f.to_pd(q) == d


def test_to_ql_accepts_string():
    q = f.to_ql("2024-07-04")
    assert (q.dayOfMonth(), q.month(), q.year()) == (4, 7, 2024)


# --------------------------------------------------------------------------- #
# build_curve
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("kind", ["LIBOR", "SOFR"])
def test_build_curve_returns_usable_curve(kind):
    quotes = _flat_quotes(BDAYS, kind).iloc[0]
    curve = f.build_curve("2024-01-08", quotes, kind)
    # A freshly bootstrapped curve discounts par at t0 and decays with time.
    assert curve.discount(0.0) == pytest.approx(1.0)
    d1 = curve.discount(1.0)
    d5 = curve.discount(5.0)
    assert 0.0 < d5 < d1 < 1.0


@pytest.mark.parametrize("method", sorted(f.CURVE_METHODS))
def test_build_curve_all_methods(method):
    quotes = _flat_quotes(BDAYS, "SOFR").iloc[0]
    curve = f.build_curve("2024-01-08", quotes, "SOFR", method=method)
    assert 0.0 < curve.discount(5.0) < 1.0


def test_build_curve_unknown_method_raises():
    quotes = _flat_quotes(BDAYS, "SOFR").iloc[0]
    with pytest.raises(ValueError, match="unknown method"):
        f.build_curve("2024-01-08", quotes, "SOFR", method="nope")


def test_build_curve_missing_quote_raises():
    quotes = _flat_quotes(BDAYS, "SOFR").iloc[0].copy()
    quotes["3M"] = np.nan
    with pytest.raises(ValueError, match="missing quotes"):
        f.build_curve("2024-01-08", quotes, "SOFR")


def test_build_curve_sets_evaluation_date():
    quotes = _flat_quotes(BDAYS, "SOFR").iloc[0]
    f.build_curve("2024-01-09", quotes, "SOFR")
    assert ql.Settings.instance().evaluationDate == f.to_ql("2024-01-09")


# --------------------------------------------------------------------------- #
# forward_dates
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("kind", ["LIBOR", "SOFR"])
def test_forward_dates_start_one_year_after_spot(kind):
    start, maturity = f.forward_dates("2024-01-08", "5Y", kind)
    cal = f.CALENDAR[kind]
    spot = cal.advance(f.to_ql("2024-01-08"), f.SPOT_DAYS, ql.Days)
    expected_start = cal.advance(spot, ql.Period("1Y"), ql.ModifiedFollowing)
    assert start == expected_start
    # 5Y tenor -> maturity is five years past the forward start.
    assert maturity == start + ql.Period("5Y")
    assert maturity > start


def test_forward_dates_tenor_lengths_ordered():
    s2, m2 = f.forward_dates("2024-01-08", "2Y", "SOFR")
    _, m10 = f.forward_dates("2024-01-08", "10Y", "SOFR")
    assert s2 < m2 < m10


# --------------------------------------------------------------------------- #
# swap_values
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("kind", ["LIBOR", "SOFR"])
def test_swap_values_flat_curve(kind):
    quotes = _flat_quotes(BDAYS, kind, level=0.04).iloc[0]
    curve = f.build_curve("2024-01-08", quotes, kind)
    start, maturity = f.forward_dates("2024-01-08", "5Y", kind)
    rate, annuity = f.swap_values(curve, start, maturity, kind)
    # On a flat 4% curve the fair forward rate sits near 4%.
    assert rate == pytest.approx(0.04, abs=5e-3)
    # Annuity is PV of 1.0/yr fixed over ~5 years: positive, a few years' worth.
    assert 3.0 < annuity < 6.0


def test_swap_values_annuity_grows_with_tenor():
    quotes = _flat_quotes(BDAYS, "SOFR").iloc[0]
    curve = f.build_curve("2024-01-08", quotes, "SOFR")
    _, a2 = f.swap_values(curve, *f.forward_dates("2024-01-08", "2Y", "SOFR"), "SOFR")
    _, a10 = f.swap_values(curve, *f.forward_dates("2024-01-08", "10Y", "SOFR"), "SOFR")
    assert a10 > a2 > 0.0


# --------------------------------------------------------------------------- #
# daily_curves
# --------------------------------------------------------------------------- #
def test_daily_curves_yields_each_business_day():
    quotes = _flat_quotes(BDAYS, "SOFR")
    skipped = []
    out = list(f.daily_curves(quotes, "SOFR", skipped))
    assert [d for d, _ in out] == list(quotes.index)
    assert skipped == []


def test_daily_curves_skips_weekend_and_holiday():
    # 2024-01-13 is a Saturday; 2024-01-15 is MLK Day (both non-business days).
    dates = ["2024-01-12", "2024-01-13", "2024-01-15", "2024-01-16"]
    quotes = _flat_quotes(dates, "SOFR")
    skipped = []
    out = list(f.daily_curves(quotes, "SOFR", skipped))
    built = [d for d, _ in out]
    assert pd.Timestamp("2024-01-12") in built
    assert pd.Timestamp("2024-01-16") in built
    skipped_dates = {d for d, _ in skipped}
    assert skipped_dates == {pd.Timestamp("2024-01-13"), pd.Timestamp("2024-01-15")}
    assert all("holiday or weekend" == reason for _, reason in skipped)


def test_daily_curves_records_build_failure():
    quotes = _flat_quotes(BDAYS, "SOFR").copy()
    quotes.loc[pd.Timestamp("2024-01-09"), "3M"] = np.nan  # breaks only that day
    skipped = []
    out = list(f.daily_curves(quotes, "SOFR", skipped))
    assert [d for d, _ in out] == [pd.Timestamp("2024-01-08"), pd.Timestamp("2024-01-10")]
    assert [d for d, _ in skipped] == [pd.Timestamp("2024-01-09")]
    assert "missing quotes" in skipped[0][1]


# --------------------------------------------------------------------------- #
# forward_panel
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("kind", ["LIBOR", "SOFR"])
def test_forward_panel_shape_and_columns(kind):
    quotes = _flat_quotes(BDAYS, kind)
    panel = f.forward_panel(quotes, kind)
    assert list(panel.index) == list(quotes.index)
    expected_cols = [f"F_{leg}" for leg in f.LEGS] + [f"DV01_{leg}" for leg in f.LEGS]
    assert set(panel.columns) == set(expected_cols)
    assert panel.index.name == "Date"


def test_forward_panel_values_plausible():
    quotes = _flat_quotes(BDAYS, "SOFR", level=0.04)
    panel = f.forward_panel(quotes, "SOFR")
    # Flat 4% curve -> every forward near 4%.
    for leg in f.LEGS:
        assert panel[f"F_{leg}"].iloc[0] == pytest.approx(0.04, abs=5e-3)
    # DV01 per 1bp per unit notional: positive and ordered by tenor.
    row = panel.iloc[0]
    assert 0.0 < row["DV01_1y2y"] < row["DV01_1y5y"] < row["DV01_1y10y"]
    # DV01 is 1bp of annuity, so a 2y leg is on the order of 2e-4.
    assert row["DV01_1y2y"] < 1e-3


def test_forward_panel_records_skipped_in_attrs():
    dates = ["2024-01-12", "2024-01-15", "2024-01-16"]  # middle day is MLK Day
    quotes = _flat_quotes(dates, "SOFR")
    panel = f.forward_panel(quotes, "SOFR")
    assert pd.Timestamp("2024-01-15") not in panel.index
    skipped = panel.attrs["skipped"]
    assert [d for d, _ in skipped] == [pd.Timestamp("2024-01-15")]


def test_forward_panel_empty_when_all_skipped():
    quotes = _flat_quotes(["2024-01-13"], "SOFR")  # Saturday only
    panel = f.forward_panel(quotes, "SOFR")
    assert panel.empty
    assert len(panel.attrs["skipped"]) == 1
