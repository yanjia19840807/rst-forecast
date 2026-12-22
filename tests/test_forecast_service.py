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
    assert response.reason == "SEASONAL_MODEL"
    assert all(isfinite(point.forecast) for point in response.forecasts)
    assert all(point.forecast >= 0 for point in response.forecasts)
    assert all(point.lower >= 0 for point in response.forecasts)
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
    assert response.model.observation_count == 31
    assert response.model.name in {"SARIMAX", "BASELINE"}
    assert all(isfinite(point.forecast) for point in response.forecasts)
    assert all(point.forecast >= 0 for point in response.forecasts)
    assert all(point.lower >= 0 for point in response.forecasts)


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
    assert response.model.name == "BASELINE"
    assert response.reason == "SHORT_HISTORY"
    assert len(response.forecasts) == 3
    assert all(point.forecast == 100 for point in response.forecasts)
    assert "2 months" in response.message
    assert "22 more months to reach 24" in response.message


def test_forecast_monthly_uses_baseline_for_fourteen_months() -> None:
    response = forecast_monthly(_monthly_history(14), Settings(max_model_iterations=5))

    assert response.model.observation_count == 14
    assert response.model.name == "BASELINE"
    assert response.reason == "SHORT_HISTORY"
    assert all(point.forecast == 100 for point in response.forecasts)


def test_forecast_monthly_still_fits_neighboring_lengths() -> None:
    response = forecast_monthly(_monthly_history(13), Settings(max_model_iterations=5))

    assert response.model.observation_count == 13
    assert response.model.name == "BASELINE"
    assert len(response.forecasts) == 3


def _uat_collapsed_monthly_request() -> MonthlyForecastRequest:
    """UAT EX-20261221-7BA0816E / 7BD53F3F history that collapsed at 50 iterations."""
    rows = [
        ("2023-10-01", 8280, 22, 9),
        ("2023-11-01", 8371, 22, 8),
        ("2023-12-01", 7359, 21, 10),
        ("2024-01-01", 8527, 23, 8),
        ("2024-02-01", 8475, 21, 8),
        ("2024-03-01", 8394, 21, 10),
        ("2024-04-01", 9997, 22, 8),
        ("2024-05-01", 8264, 23, 8),
        ("2024-06-01", 9307, 20, 10),
        ("2024-07-01", 10449, 23, 8),
        ("2024-08-01", 8291, 22, 9),
        ("2024-09-01", 8393, 21, 9),
        ("2024-10-01", 8964, 23, 8),
        ("2024-11-01", 7688, 21, 9),
        ("2024-12-01", 8645, 22, 9),
        ("2025-01-01", 7738, 23, 8),
        ("2025-02-01", 10114, 20, 8),
        ("2025-03-01", 10105, 21, 10),
        ("2025-04-01", 10962, 22, 8),
        ("2025-05-01", 8380, 22, 9),
        ("2025-06-01", 8219, 21, 9),
        ("2025-07-01", 9253, 23, 8),
        ("2025-08-01", 7198, 21, 10),
        ("2025-09-01", 10237, 22, 8),
        ("2025-10-01", 6602, 23, 8),
        ("2025-11-01", 7496, 20, 10),
        ("2025-12-01", 8667, 23, 8),
        ("2026-01-01", 7574, 21, 10),
        ("2026-02-01", 7152, 17, 11),
        ("2026-03-01", 8643, 21, 10),
        ("2026-04-01", 9871, 22, 8),
        ("2026-05-01", 7836, 18, 13),
        ("2026-06-01", 9051, 21, 9),
        ("2026-07-01", 10086, 23, 8),
        ("2026-08-01", 8287, 20, 11),
        ("2026-09-01", 9453, 20, 10),
    ]
    return MonthlyForecastRequest(
        history=[
            MonthlyActual(
                date_month=date.fromisoformat(month),
                actual_volume=volume,
                work_days=work_days,
                weekend_days=weekend_days,
                commercial_ratio=0,
            )
            for month, volume, work_days, weekend_days in rows
        ],
        future=[
            MonthlyFuture(
                date_month=date(2026, 10, 1),
                work_days=20,
                weekend_days=11,
                commercial_ratio=0,
            ),
            MonthlyFuture(
                date_month=date(2026, 11, 1),
                work_days=21,
                weekend_days=9,
                commercial_ratio=0,
            ),
            MonthlyFuture(
                date_month=date(2026, 12, 1),
                work_days=22,
                weekend_days=9,
                commercial_ratio=0,
            ),
        ],
    )


def test_forecast_monthly_keeps_uat_history_near_recent_actuals() -> None:
    response = forecast_monthly(_uat_collapsed_monthly_request(), Settings())

    forecasts = [point.forecast for point in response.forecasts]
    assert len(forecasts) == 3
    assert all(value > 4000 for value in forecasts)
    assert all(isfinite(value) for value in forecasts)


def test_forecast_daily_uses_baseline_for_nine_days() -> None:
    response = forecast_daily(_daily_history(9), Settings(max_model_iterations=5))

    assert response.model.observation_count == 9
    assert response.model.name == "BASELINE"
    assert response.reason == "SHORT_HISTORY"
    assert len(response.forecasts) == 3
    assert all(point.forecast == 100 for point in response.forecasts)
    assert "19 more days to reach 28" in response.message


def test_forecast_daily_still_fits_neighboring_lengths() -> None:
    response = forecast_daily(_daily_history(8), Settings(max_model_iterations=5))

    assert response.model.observation_count == 8
    assert response.model.name == "BASELINE"
    assert len(response.forecasts) == 3


def test_forecast_monthly_uses_sarimax_from_twenty_four_months() -> None:
    response = forecast_monthly(_monthly_history(24), Settings())

    assert response.model.name == "SARIMAX"
    assert response.reason == "SEASONAL_MODEL"
    assert response.model.observation_count == 24


def test_forecast_monthly_repeats_last_year_when_history_has_twelve_months() -> None:
    periods = list(pd.period_range("2025-01", periods=14, freq="M"))
    future = list(pd.period_range("2026-03", periods=3, freq="M"))
    request = MonthlyForecastRequest(
        history=[
            MonthlyActual(
                date_month=_month_end(period),
                actual_volume=100 + index,
                work_days=22,
                weekend_days=8,
            )
            for index, period in enumerate(periods)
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

    response = forecast_monthly(request, Settings())

    assert response.model.name == "BASELINE"
    assert [point.forecast for point in response.forecasts] == [102, 103, 104]


def test_forecast_daily_uses_sarimax_from_twenty_eight_days() -> None:
    response = forecast_daily(_daily_history(28), Settings())

    assert response.model.name == "SARIMAX"
    assert response.reason == "SEASONAL_MODEL"
    assert all(point.forecast >= 0 for point in response.forecasts)


def test_forecast_daily_allows_history_gaps() -> None:
    request = _daily_request()
    # Drop a mid-window day; last history date stays 2026-07-31 so Aug future is valid.
    request.history = [row for row in request.history if row.date.day != 15]

    response = forecast_daily(request, Settings(max_model_iterations=1))

    assert len(response.forecasts) == 31
    assert response.model.observation_count == 30
    assert response.model.name in {"SARIMAX", "BASELINE"}
    assert all(point.forecast >= 0 for point in response.forecasts)
