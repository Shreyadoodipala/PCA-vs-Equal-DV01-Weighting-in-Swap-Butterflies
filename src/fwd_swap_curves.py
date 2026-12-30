"""
LIBOR and SOFR curves, and 1y2y / 1y5y / 1y10y forward swap values, in QuantLib.

Conventions
  LIBOR : 3M LIBOR fixing + 1Y-12Y par swaps (annual Act/360 fixed vs 3M LIBOR).
          Single curve: the same curve projects and discounts.
          The 6M and 12M fixings are NOT used (different tenor basis from 3M).
  SOFR  : OIS par rates 1M-12Y (annual Act/360 both legs, 2-day payment lag).
  Both  : T+2 spot, modified following, forward start = spot + 1Y.

Usage
  libor = load_quotes("libor.csv")
  panel = forward_panel(libor, "LIBOR")   # forward rates + DV01s, one row a day

The strategy (PCA, hedges, signal, marking, P&L) is in butterfly_strategy.py.
"""
import pandas as pd
import QuantLib as ql

FORWARD_START = "1Y"
LEGS = {"1y2y": "2Y", "1y5y": "5Y", "1y10y": "10Y"}

SWAP_TENORS = ["1Y", "2Y", "3Y", "4Y", "5Y", "6Y", "7Y", "8Y", "9Y", "10Y", "12Y"]
NODES = {
    "LIBOR": ["3M"] + SWAP_TENORS,
    "SOFR": ["1M", "3M", "6M", "9M"] + SWAP_TENORS,
}

LIBOR_CAL = ql.JointCalendar(
    ql.UnitedStates(ql.UnitedStates.Settlement), ql.UnitedKingdom()
)
SOFR_CAL = ql.Sofr().fixingCalendar()
CALENDAR = {"LIBOR": LIBOR_CAL, "SOFR": SOFR_CAL}

A360 = ql.Actual360()
MF = ql.ModifiedFollowing
SPOT_DAYS = 2
SOFR_PAY_LAG = 2

# Bootstrapping methods: name -> QuantLib piecewise curve class.
# Each class takes (reference_date, helpers, day_counter) identically.
# log_linear_discount (default): local and stable. 
# The others trade locality for smoother forwards.
CURVE_METHODS = {
    "log_linear_discount": ql.PiecewiseLogLinearDiscount,
    "linear_zero": ql.PiecewiseLinearZero,
    "cubic_zero": ql.PiecewiseCubicZero,
    "log_cubic_discount": ql.PiecewiseLogCubicDiscount,
}
DEFAULT_METHOD = "log_linear_discount"


# ---------------------------------------------------------------- input data
def load_quotes(path, quoted_in_percent=False, **read_csv_kwargs):
    """Read a quote file and return rates as decimals (0.0425, not 4.25)."""
    df = pd.read_csv(path, **read_csv_kwargs)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.set_index("Date").sort_index().astype(float)
    if df.index.has_duplicates:
        raise ValueError(f"{path}: duplicate dates")
    df = df / 100.0 if quoted_in_percent else df
    level = df["5Y"].median()
    if not 0.002 < level < 0.15:
        raise ValueError(f"{path}: median 5Y is {level:.4%}; check quoted_in_percent")
    return df


def to_ql(d):
    d = pd.Timestamp(d)
    return ql.Date(d.day, d.month, d.year)


def to_pd(d):
    return pd.Timestamp(d.year(), d.month(), d.dayOfMonth())


# ---------------------------------------------------------------- bootstrap
def build_curve(date, quotes, kind, method=DEFAULT_METHOD):
    """Bootstrap one day's curve. quotes: Series of decimals indexed by tenor.

    method: key into CURVE_METHODS selecting the piecewise curve class
    (default "log_linear_discount").
    """
    try:
        curve_class = CURVE_METHODS[method]
    except KeyError:
        raise ValueError(
            f"unknown method {method!r}; choose from {sorted(CURVE_METHODS)}"
        )
    today = to_ql(date)
    ql.Settings.instance().evaluationDate = today

    missing = [t for t in NODES[kind] if pd.isna(quotes.get(t))]
    if missing:
        raise ValueError(f"missing quotes {missing}")

    helpers = []
    for tenor in NODES[kind]:
        q = ql.QuoteHandle(ql.SimpleQuote(float(quotes[tenor])))
        if kind == "SOFR":
            helpers.append(
                ql.OISRateHelper(
                    SPOT_DAYS, ql.Period(tenor), q, ql.Sofr(),
                    ql.YieldTermStructureHandle(), False, SOFR_PAY_LAG,
                    MF, ql.Annual, SOFR_CAL, endOfMonth=False,
                )
            )
        elif tenor == "3M":
            helpers.append(ql.DepositRateHelper(q, ql.USDLibor(ql.Period("3M"))))
        else:
            helpers.append(
                ql.SwapRateHelper(
                    q, ql.Period(tenor), LIBOR_CAL, ql.Annual, MF, A360,
                    ql.USDLibor(ql.Period("3M")),
                )
            )
    curve = curve_class(today, helpers, ql.Actual365Fixed())
    curve.discount(1.0)  # force the bootstrap so any failure surfaces here
    return curve


# ---------------------------------------------------------------- swaps
def forward_dates(date, tenor, kind):
    """Start and maturity of a swap starting 1Y after spot."""
    cal = CALENDAR[kind]
    spot = cal.advance(to_ql(date), SPOT_DAYS, ql.Days)
    start = cal.advance(spot, ql.Period(FORWARD_START), MF)
    return start, start + ql.Period(tenor)


def swap_values(curve, start, maturity, kind):
    """(par rate, annuity) of the swap with these dates, on this curve.

    annuity = PV of 1.00 of fixed rate per 1.00 notional; DV01 = annuity * 1bp.
    """
    handle = ql.YieldTermStructureHandle(curve)
    schedule = ql.Schedule(
        start, maturity, ql.Period(ql.Annual), CALENDAR[kind], MF, MF,
        ql.DateGeneration.Backward, False,
    )
    if kind == "SOFR":
        swap = ql.OvernightIndexedSwap(
            ql.Swap.Payer, 1.0, schedule, 0.01, A360, ql.Sofr(handle),
            0.0, SOFR_PAY_LAG, MF, SOFR_CAL,
        )
    else:
        index = ql.USDLibor(ql.Period("3M"), handle)
        float_schedule = ql.Schedule(
            start, maturity, ql.Period("3M"), LIBOR_CAL, MF, MF,
            ql.DateGeneration.Backward, False,
        )
        swap = ql.VanillaSwap(
            ql.Swap.Payer, 1.0, schedule, 0.01, A360,
            float_schedule, index, 0.0, index.dayCounter(),
        )
    swap.setPricingEngine(ql.DiscountingSwapEngine(handle))
    return swap.fairRate(), abs(swap.fixedLegBPS()) / 1e-4


# ---------------------------------------------------------------- outputs
def daily_curves(quotes, kind, skipped, method=DEFAULT_METHOD):
    """Yield (date, curve), recording every date that cannot be built."""
    for date, row in quotes.iterrows():
        if not CALENDAR[kind].isBusinessDay(to_ql(date)):
            skipped.append((date, "holiday or weekend"))
            continue
        try:
            curve = build_curve(date, row, kind, method)
        except (ValueError, RuntimeError) as err:
            skipped.append((date, str(err)))
            continue
        yield date, curve


def forward_panel(quotes, kind, method=DEFAULT_METHOD):
    """Constant-maturity 1y2y/1y5y/1y10y: feeds the PCA and the trade sizing.

    F_*    par forward rate (decimal)
    DV01_* value of 1bp per 1.00 of notional
    method selects the bootstrapping curve (see CURVE_METHODS).
    Skipped dates are listed in panel.attrs["skipped"].
    """
    rows, skipped = {}, []
    for date, curve in daily_curves(quotes, kind, skipped, method):
        row = {}
        for leg, tenor in LEGS.items():
            rate, annuity = swap_values(curve, *forward_dates(date, tenor, kind), kind)
            row[f"F_{leg}"], row[f"DV01_{leg}"] = rate, annuity * 1e-4
        rows[date] = row
    panel = pd.DataFrame.from_dict(rows, orient="index").rename_axis("Date")
    panel.attrs["skipped"] = skipped
    return panel
