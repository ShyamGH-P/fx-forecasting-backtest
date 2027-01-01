"""Load and clean the Federal Reserve H.10 daily exchange rates.

Every rate is quoted as units of currency per US dollar, so a RISE means the
currency has WEAKENED against the dollar.
"""
from pathlib import Path

import pandas as pd

RAW_PATH = Path(__file__).resolve().parents[1] / "data" / "Foreign_Exchange_Rates.xls"

DATE_COLUMN = "Time Serie"
MISSING_TOKEN = "ND"  # how this file marks days with no published rate

# First day of the final test period. Never use it for EDA or model selection.
HOLDOUT_START = pd.Timestamp("2018-01-01")

# Currency code -> exact column name in the file ("ZELAND" is the file's typo).
COLUMNS = {
    "AUD": "AUSTRALIA - AUSTRALIAN DOLLAR/US$",
    "EUR": "EURO AREA - EURO/US$",
    "NZD": "NEW ZEALAND - NEW ZELAND DOLLAR/US$",
    "GBP": "UNITED KINGDOM - UNITED KINGDOM POUND/US$",
    "BRL": "BRAZIL - REAL/US$",
    "CAD": "CANADA - CANADIAN DOLLAR/US$",
    "CNY": "CHINA - YUAN/US$",
    "HKD": "HONG KONG - HONG KONG DOLLAR/US$",
    "INR": "INDIA - INDIAN RUPEE/US$",
    "KRW": "KOREA - WON/US$",
    "MXN": "MEXICO - MEXICAN PESO/US$",
    "ZAR": "SOUTH AFRICA - RAND/US$",
    "SGD": "SINGAPORE - SINGAPORE DOLLAR/US$",
    "DKK": "DENMARK - DANISH KRONE/US$",
    "JPY": "JAPAN - YEN/US$",
    "MYR": "MALAYSIA - RINGGIT/US$",
    "NOK": "NORWAY - NORWEGIAN KRONE/US$",
    "SEK": "SWEDEN - KRONA/US$",
    "LKR": "SRI LANKA - SRI LANKAN RUPEE/US$",
    "CHF": "SWITZERLAND - FRANC/US$",
    "TWD": "TAIWAN - NEW TAIWAN DOLLAR/US$",
    "THB": "THAILAND - BAHT/US$",
}

# Last day of a hard US dollar peg. The series is used only after this date.
PEG_END = {
    "CNY": pd.Timestamp("2005-07-21"),
    "MYR": pd.Timestamp("2005-07-21"),
}

# Pegged or tightly managed currencies, reported separately in the results.
MANAGED = frozenset({"CNY", "DKK", "HKD", "LKR"})

# (code, date, bad value). DKK: implies 7.08 kroner per euro against a ~7.45 peg.
KNOWN_ERRORS = [("DKK", pd.Timestamp("2000-11-28"), 8.2780)]

# Unusual one-day spikes with no proof of error. Kept in the data, listed here.
SUSPICIOUS = [
    ("INR", pd.Timestamp("2007-10-09"), 38.48),
    ("CNY", pd.Timestamp("2008-09-12"), 6.7810),
]


def load_raw(path: Path | str = RAW_PATH) -> pd.DataFrame:
    """Read the file as text, so unexpected values cannot be hidden."""
    # The extension says .xls, but the file is really a CSV.
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def clean_rates(raw: pd.DataFrame) -> pd.DataFrame:
    """Return numeric rates: one row per date, one column per currency code.

    Missing days stay missing (NaN). Nothing is filled or interpolated.
    """
    absent = [name for name in [DATE_COLUMN, *COLUMNS.values()] if name not in raw]
    if absent:
        raise ValueError(f"Missing columns: {absent}")

    dates = pd.to_datetime(raw[DATE_COLUMN], format="%d-%m-%Y")
    text = raw[list(COLUMNS.values())].set_axis(list(COLUMNS), axis=1)
    text.index = pd.DatetimeIndex(dates, name="date")

    # Only "ND" may become NaN. Any other text raises an error.
    rates = text.mask(text == MISSING_TOKEN).apply(pd.to_numeric).astype(float)

    if rates.index.has_duplicates:
        raise ValueError("Duplicate dates found")
    if (rates <= 0).any().any():
        raise ValueError("Exchange rates must be positive")

    rates = rates.sort_index()
    for code, date, bad_value in KNOWN_ERRORS:
        # Check the value too, so a corrected source file is left alone.
        if date in rates.index and rates.at[date, code] == bad_value:
            rates.at[date, code] = float("nan")
    return rates


def get_series(rates: pd.DataFrame, code: str) -> pd.Series:
    """Return one currency's usable history, without missing days or peg years."""
    if code not in rates:
        raise ValueError(f"Unknown currency {code!r}. Choose from {list(rates)}")
    series = rates[code].dropna()
    if code in PEG_END:
        series = series[series.index > PEG_END[code]]
    return series


def split_holdout(
    series: pd.Series, holdout_start: pd.Timestamp = HOLDOUT_START
) -> tuple[pd.Series, pd.Series]:
    """Split into (development, holdout). Development ends before holdout_start."""
    is_holdout = series.index >= holdout_start
    return series[~is_holdout], series[is_holdout]
