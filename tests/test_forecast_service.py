from datetime import date, timedelta
from math import isfinite, sin

import pandas as pd
import pytest

import statsmodels.api as sm

from rst_forecast.forecast_service import (
    ForecastInputError,
    _month_end_index,
    _supported_index,
    forecast_daily,
    forecast_monthly,
)
from rst_forecast.schemas import (
    DailyActual,
    DailyForecastRequest,
    DailyFuture,
    MonthlyActual,
    MonthlyForecastRequest,
    MonthlyFuture,
)
from rst_forecast.settings import Settings


def _month_end(period: pd.Period) -> date:
    return period.to_timestamp(how="end").date()


def _request() -> MonthlyForecastRequest:
    history_periods = pd.period_range("2021-01", periods=48, freq="M")
    future_periods = pd.period_range("2025-01", periods=3, freq="M")
    return MonthlyForecastRequest(
        history=[
            MonthlyActual(
                date_month=_month_end(period),
                actual_volume=1_000 + index * 8 + 100 * sin(index * 2 * 3.14159 / 12),
                work_days=22,
                weekend_days=8,
                commercial_ratio=0.05,
            )
            for index, period in enumerate(history_periods)
        ],
        future=[
            MonthlyFuture(
                date_month=_month_end(period),
                work_days=22,
                weekend_days=8,
                commercial_ratio=0.05,
            )
            for period in future_periods
        ],
    )


def test_forecast_monthly_returns_requested_horizon() -> None:
    response = forecast_monthly(_request(), Settings(max_model_iterations=1))

    assert len(response.forecasts) == 3
    assert response.model.name == "SARIMAX"
    assert response.model.order == (1, 1, 1)
    assert response.model.seasonal_order == (1, 1, 1, 12)
    assert response.model.observation_count == 48
    assert all(isfinite(point.forecast) for point in response.forecasts)
    assert all(point.lower <= point.upper for point in response.forecasts)


def test_forecast_monthly_rejects_gap_before_future() -> None:
    request = _request()
    request.future[0].date_month = request.future[1].date_month

    with pytest.raises(ForecastInputError, match="duplicate months"):
        forecast_monthly(request, Settings())


def test_forecast_monthly_allows_history_gaps() -> None:
    """Fit only months with Actual; gaps allowed (Excel demo dropna)."""
    all_periods = list(pd.period_range("2021-01", periods=48, freq="M"))
    history_periods = [period for period in all_periods if period.strftime("%Y-%m") != "2023-06"]
    future_periods = pd.period_range("2025-01", periods=3, freq="M")
    request = MonthlyForecastRequest(
        history=[
            MonthlyActual(
                date_month=_month_end(period),
                actual_volume=1_000 + index * 8 + 100 * sin(index * 2 * 3.14159 / 12),
                work_days=22,
                weekend_days=8,
                commercial_ratio=0.05,
            )
            for index, period in enumerate(history_periods)
        ],
        future=[
            MonthlyFuture(
                date_month=_month_end(period),
                work_days=22,
                weekend_days=8,
                commercial_ratio=0.05,
            )
            for period in future_periods
        ],
    )

    response = forecast_monthly(request, Settings(max_model_iterations=1))

    assert len(response.forecasts) == 3
    assert response.model.observation_count == 47


def _daily_request() -> DailyForecastRequest:
    history_dates = pd.date_range("2026-07-01", periods=31, freq="D")
    future_dates = pd.date_range("2026-08-01", periods=31, freq="D")
    return DailyForecastRequest(
        history=[
            DailyActual(
                date=day.date(),
                actual_volume=80 + index * 0.4 + 10 * sin(index * 2 * 3.14159 / 7),
                is_working_day=day.dayofweek < 5,
                is_holiday=False,
                daily_adjustment_ratio=0.05,
            )
            for index, day in enumerate(history_dates)
        ],
        future=[
            DailyFuture(
                date=day.date(),
                is_working_day=day.dayofweek < 5,
                is_holiday=False,
                daily_adjustment_ratio=0.05,
            )
            for day in future_dates
        ],
    )


def test_forecast_daily_returns_requested_horizon() -> None:
    response = forecast_daily(_daily_request(), Settings(max_model_iterations=1))

    assert len(response.forecasts) == 31
    assert response.model.seasonal_order == (1, 1, 1, 7)
    assert response.model.observation_count == 31
    assert all(isfinite(point.forecast) for point in response.forecasts)


def _monthly_history(count: int) -> MonthlyForecastRequest:
    periods = list(pd.period_range("2024-01", periods=count, freq="M"))
    future = list(pd.period_range(periods[-1] + 1, periods=3, freq="M"))
    return MonthlyForecastRequest(
        history=[
            MonthlyActual(
                date_month=_month_end(period),
                actual_volume=100,
                work_days=22,
                weekend_days=8,
            )
            for period in periods
        ],
        future=[
            MonthlyFuture(
                date_month=_month_end(period),
                work_days=22,
                weekend_days=8,
            )
            for period in future
        ],
    )


def _daily_history(count: int) -> DailyForecastRequest:
    start = date(2026, 1, 1)
    history = [start + timedelta(days=index) for index in range(count)]
    future = [history[-1] + timedelta(days=index) for index in range(1, 4)]
    return DailyForecastRequest(
        history=[
            DailyActual(
                date=day,
                actual_volume=100,
                is_working_day=day.weekday() < 5,
                is_holiday=False,
            )
            for day in history
        ],
        future=[
            DailyFuture(
                date=day,
                is_working_day=day.weekday() < 5,
                is_holiday=False,
            )
            for day in future
        ],
    )


def test_two_month_history_keeps_a_forecastable_index() -> None:
    """pandas cannot infer a month frequency from two stamps.

    UAT statsmodels then raises ValueError: No supported index is available.
    """
    periods = list(pd.period_range("2026-11", periods=2, freq="M"))
    index = _supported_index(_month_end_index(periods), "ME")

    assert isinstance(index, pd.DatetimeIndex)
    assert index.freq is not None
    series = pd.Series([49000.0, 50500.0], index=index, dtype=float)
    exog = pd.DataFrame({"workdays": [21.0, 23.0]}, index=index)
    model = sm.tsa.SARIMAX(
        series,
        exog=exog,
        order=(1, 1, 1),
        seasonal_order=(1, 1, 1, 12),
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    assert model._index_generated is False


def test_forecast_monthly_fits_two_months() -> None:
    response = forecast_monthly(_monthly_history(2), Settings(max_model_iterations=5))

    assert response.model.observation_count == 2
    assert len(response.forecasts) == 3
    assert all(isfinite(point.forecast) for point in response.forecasts)


def test_forecast_monthly_rejects_unfittable_length() -> None:
    with pytest.raises(ForecastInputError, match="14 months of history cannot be fitted"):
        forecast_monthly(_monthly_history(14), Settings(max_model_iterations=5))


def test_forecast_monthly_still_fits_neighboring_lengths() -> None:
    response = forecast_monthly(_monthly_history(13), Settings(max_model_iterations=5))

    assert response.model.observation_count == 13
    assert len(response.forecasts) == 3


def test_forecast_daily_rejects_unfittable_length() -> None:
    with pytest.raises(ForecastInputError, match="9 days of history cannot be fitted"):
        forecast_daily(_daily_history(9), Settings(max_model_iterations=5))


def test_forecast_daily_still_fits_neighboring_lengths() -> None:
    response = forecast_daily(_daily_history(8), Settings(max_model_iterations=5))

    assert response.model.observation_count == 8
    assert len(response.forecasts) == 3


def test_forecast_daily_allows_history_gaps() -> None:
    request = _daily_request()
    # Drop a mid-window day; last history date stays 2026-07-31 so Aug future is valid.
    request.history = [row for row in request.history if row.date.day != 15]

    response = forecast_daily(request, Settings(max_model_iterations=1))

    assert len(response.forecasts) == 31
    assert response.model.observation_count == 30
