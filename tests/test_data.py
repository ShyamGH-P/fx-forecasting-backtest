"""Tests for src/data.py: small invented tables first, then the real file."""
import pandas as pd
import pytest

from src.data import (
    COLUMNS,
    DATE_COLUMN,
    HOLDOUT_START,
    SUSPICIOUS,
    clean_rates,
    get_series,
    load_raw,
    split_holdout,
)


def make_raw(dates, **overrides):
    """Build a small raw table. Every rate is "1.5" unless overridden by code."""
    table = {DATE_COLUMN: dates}
    for code, column in COLUMNS.items():
        table[column] = overrides.get(code, ["1.5"] * len(dates))
    return pd.DataFrame(table)


@pytest.fixture(scope="module")
def real_rates():
    return clean_rates(load_raw())


# --- Cleaning rules, on invented data ---


def test_dates_are_read_day_first():
    rates = clean_rates(make_raw(["03-01-2000"]))
    assert rates.index[0] == pd.Timestamp(2000, 1, 3)


def test_nd_stays_missing_and_is_not_filled():
    raw = make_raw(["03-01-2000", "04-01-2000", "05-01-2000"], EUR=["0.9", "ND", "1.1"])
    rates = clean_rates(raw)
    assert rates["EUR"].isna().tolist() == [False, True, False]


def test_unexpected_text_raises_an_error():
    with pytest.raises(ValueError):
        clean_rates(make_raw(["03-01-2000"], EUR=["n/a"]))


def test_duplicate_dates_raise_an_error():
    with pytest.raises(ValueError, match="Duplicate"):
        clean_rates(make_raw(["03-01-2000", "03-01-2000"]))


def test_non_positive_rate_raises_an_error():
    with pytest.raises(ValueError, match="positive"):
        clean_rates(make_raw(["03-01-2000"], EUR=["0"]))


def test_missing_column_raises_an_error():
    raw = make_raw(["03-01-2000"]).drop(columns=COLUMNS["NZD"])
    with pytest.raises(ValueError, match="ZELAND"):
        clean_rates(raw)


def test_missing_days_are_dropped_per_currency():
    raw = make_raw(["03-01-2000", "04-01-2000"], EUR=["0.9", "ND"])
    rates = clean_rates(raw)
    assert len(get_series(rates, "EUR")) == 1
    assert len(get_series(rates, "GBP")) == 2


def test_known_error_is_removed_only_if_the_value_matches():
    bad = clean_rates(make_raw(["28-11-2000"], DKK=["8.2780"]))
    corrected = clean_rates(make_raw(["28-11-2000"], DKK=["8.7278"]))
    assert pd.isna(bad["DKK"].iloc[0])
    assert corrected["DKK"].iloc[0] == 8.7278


def test_unknown_currency_raises_an_error():
    with pytest.raises(ValueError, match="Unknown currency"):
        get_series(clean_rates(make_raw(["03-01-2000"])), "XXX")


def test_split_puts_the_boundary_day_in_the_holdout():
    dates = pd.to_datetime(["2017-12-29", "2018-01-01", "2018-01-02"])
    development, holdout = split_holdout(pd.Series([1.0, 2.0, 3.0], index=dates))
    assert development.tolist() == [1.0]
    assert holdout.tolist() == [2.0, 3.0]


# --- Facts about the real file ---


def test_real_file_has_the_expected_shape(real_rates):
    assert real_rates.shape == (5217, 22)
    assert real_rates.index.is_monotonic_increasing
    # 4,359 "ND" values plus the one DKK error we removed.
    assert real_rates.isna().sum().sum() == 4360


@pytest.mark.parametrize("code", ["CNY", "MYR"])
def test_pegged_series_start_after_the_peg(real_rates, code):
    assert get_series(real_rates, code).index[0] == pd.Timestamp("2005-07-22")


def test_suspicious_values_are_kept(real_rates):
    for code, date, value in SUSPICIOUS:
        assert real_rates.at[date, code] == value


def test_real_holdout_is_2018_to_2019(real_rates):
    development, holdout = split_holdout(get_series(real_rates, "EUR"))
    assert development.index.max() < HOLDOUT_START <= holdout.index.min()
    assert len(holdout) == 498
