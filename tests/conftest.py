"""Shared pytest fixtures and path setup for the test suite.

Adds ``src/`` to ``sys.path`` so ``import cleaning`` works regardless of the directory pytest is launched from, 
and provides small synthetic curve data so the tests never touch the real Excel workbook or the network.
"""
import datetime as dt
import sys
from pathlib import Path

import pandas as pd
import pytest

SRC = Path(__file__).resolve().parent.parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import cleaning


@pytest.fixture
def clean():
    """The module under test."""
    return cleaning


def _ticker_rows(curve, tenor, dates, values):
    """Build long-format rows for one (curve, tenor) series."""
    ticker = cleaning.TICKERS[curve][tenor]
    return [
        {"ticker": ticker, "date": pd.Timestamp(d), "value": v}
        for d, v in zip(dates, values)
    ]


@pytest.fixture
def sofr_dates():
    """Five consecutive business days (Mon-Fri) known to be SOFR business days."""
    return [dt.date(2024, 1, 8) + dt.timedelta(days=i) for i in range(5)]


@pytest.fixture
def sofr_raw(sofr_dates):
    """A minimal but complete LONG frame for the SOFR curve: every REQUIRED
    tenor quoted on every day in ``sofr_dates``, values in percent."""
    rows = []
    required = cleaning.REQUIRED["SOFR"]
    # Give each tenor a distinct, monotonically rising level so moves are easy to reason about.
    base = {t: 5.0 + 0.01 * i for i, t in enumerate(required)}
    for t in required:
        vals = [base[t] + 0.01 * d for d in range(len(sofr_dates))]
        rows += _ticker_rows("SOFR", t, sofr_dates, vals)
    return pd.DataFrame(rows)
