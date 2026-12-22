import logging
from collections.abc import Sequence
from datetime import date, timedelta
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm

from rst_forecast.schemas import (
    DailyActual,
    DailyForecastPoint,
    DailyForecastRequest,
    DailyForecastResponse,
    DailyFuture,
    ForecastPoint,
    ModelMetadata,
    MonthlyActual,
    MonthlyForecastRequest,
    MonthlyForecastResponse,
    MonthlyFuture,
)
from rst_forecast.settings import Settings

LOGGER = logging.getLogger(__name__)

# Excel VolMonth SARIMAX: (1,1,1)x(1,1,1,12) plus calendar regressors.
# statsmodels defaults to 50 iterations. Some 36-month UAT histories need
# about 80 before the monthly fit converges; 50 can return a collapsed path.
MONTHLY_ORDER = (1, 1, 1)
MONTHLY_SEASONAL_ORDER = (1, 1, 1, 12)
MONTHLY_MAX_ITERATIONS = 200
# Reject a first forecast month below this share of recent Actual median.
MONTHLY_FORECAST_FLOOR_RATIO = 0.25
MONTHLY_FORECAST_CEILING_RATIO = 3.0
MONTHLY_SEASONAL_MIN = 24
DAILY_ORDER = (1, 1, 1)
DAILY_SEASONAL_ORDER = (1, 1, 1, 7)
DAILY_SEASONAL_MIN = 28
DAILY_WEEKDAY_MIN = 7
MONTHLY_BASELINE_MIN = 12
BASELINE_ORDER = (0, 0, 0)
BASELINE_SEASONAL_ORDER = (0, 0, 0, 0)


class ForecastInputError(ValueError):
    """Raised when forecast input is inconsistent."""


def _clip_forecast(
    mean: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    clipped_mean = np.maximum(mean, 0.0)
    clipped_lower = np.maximum(lower, 0.0)
    clipped_upper = np.maximum(upper, clipped_mean)
    return clipped_mean, clipped_lower, clipped_upper


def _recent_median(values: Sequence[float]) -> float:
    return float(np.median(values)) if values else 0.0


def _monthly_unusable(history: Sequence[MonthlyActual], mean: np.ndarray) -> bool:
    if mean.size == 0 or not bool(np.isfinite(mean).all()):
        return True
    recent = [float(row.actual_volume) for row in history[-12:]]
    median = _recent_median(recent)
    peak = max(recent) if recent else 0.0
    small_negative = max(1.0, 0.05 * median) if median > 0 else 1.0
    if bool((mean < -small_negative).any()):
        return True
    if median > 0 and float(mean[0]) < MONTHLY_FORECAST_FLOOR_RATIO * median:
        return True
    if peak > 0 and bool((mean > MONTHLY_FORECAST_CEILING_RATIO * peak).any()):
        return True
    return False


def _daily_unusable(
    history: Sequence[DailyActual],
    mean: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> bool:
    if mean.size == 0 or not bool(np.isfinite(mean).all()):
        return True
    if not bool(np.isfinite(lower).all()) or not bool(np.isfinite(upper).all()):
        return True
    values = [float(row.actual_volume) for row in history]
    median = _recent_median(values)
    peak = max(values) if values else 0.0
    small_negative = max(50.0, 0.10 * median) if median > 0 else 50.0
    if bool((mean < -small_negative).any()):
        return True
    if peak > 0 and bool((mean > MONTHLY_FORECAST_CEILING_RATIO * peak).any()):
        return True
    width_limit = 100.0 * max(1.0, peak)
    if bool(((upper - lower) > width_limit).any()):
        return True
    return False


def _baseline_interval(history_values: Sequence[float], mean: float) -> tuple[float, float]:
    spread = float(np.std(history_values)) if len(history_values) > 1 else 0.0
    lower = max(0.0, mean - 1.96 * spread)
    upper = max(mean, mean + 1.96 * spread)
    return lower, upper


def _monthly_baseline(
    history: Sequence[MonthlyActual],
    future: Sequence[MonthlyFuture],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    by_month = {row.date_month.month: float(row.actual_volume) for row in history}
    last_actual = float(history[-1].actual_volume)
    use_seasonal = len(history) >= MONTHLY_BASELINE_MIN
    history_values = [float(row.actual_volume) for row in history]
    means: list[float] = []
    lowers: list[float] = []
    uppers: list[float] = []
    for row in future:
        mean = by_month.get(row.date_month.month, last_actual) if use_seasonal else last_actual
        lower, upper = _baseline_interval(history_values, mean)
        means.append(mean)
        lowers.append(lower)
        uppers.append(upper)
    return (
        np.asarray(means, dtype=float),
        np.asarray(lowers, dtype=float),
        np.asarray(uppers, dtype=float),
    )


def _daily_baseline(
    history: Sequence[DailyActual],
    future: Sequence[DailyFuture],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    last_actual = float(history[-1].actual_volume)
    by_weekday: dict[int, float] = {}
    for row in history:
        by_weekday[row.date.weekday()] = float(row.actual_volume)
    use_weekday = len(history) >= DAILY_WEEKDAY_MIN
    history_values = [float(row.actual_volume) for row in history]
    means: list[float] = []
    lowers: list[float] = []
    uppers: list[float] = []
    for row in future:
        mean = by_weekday.get(row.date.weekday(), last_actual) if use_weekday else last_actual
        lower, upper = _baseline_interval(history_values, mean)
        means.append(mean)
        lowers.append(lower)
        uppers.append(upper)
    return (
        np.asarray(means, dtype=float),
        np.asarray(lowers, dtype=float),
        np.asarray(uppers, dtype=float),
    )


def _monthly_message(reason: str, history_count: int, last_actual: float, used_seasonal_naive: bool) -> str:
    if reason == "SEASONAL_MODEL":
        return f"Monthly forecast used SARIMAX with {history_count} months of Actual."
    if reason == "SHORT_HISTORY":
        if used_seasonal_naive:
            action = (
                f"Add at least {MONTHLY_SEASONAL_MIN - history_count} more months to reach "
                f"{MONTHLY_SEASONAL_MIN}"
            )
            method = "repeated the same month last year"
        else:
            to_twelve = max(0, MONTHLY_BASELINE_MIN - history_count)
            to_seasonal = max(0, MONTHLY_SEASONAL_MIN - history_count)
            action = (
                f"Add at least {to_twelve} more months to reach {MONTHLY_BASELINE_MIN}, "
                f"or {to_seasonal} more months to reach {MONTHLY_SEASONAL_MIN}"
            )
            method = f"repeated the last Actual, {last_actual:g}"
        return (
            f"Monthly history has {history_count} months. This run {method}. "
            f"{action}, in Associated Data → Volume Input → Monthly."
        )
    return (
        "The seasonal model could not produce a usable monthly forecast, so this run used "
        "the monthly baseline. Check Monthly Volume and run again in "
        "Associated Data → Volume Input → Monthly."
    )


def _daily_message(reason: str, history_count: int) -> str:
    if reason == "SEASONAL_MODEL":
        return f"Daily forecast used SARIMAX with {history_count} days of Actual."
    if reason == "SHORT_HISTORY":
        if history_count < DAILY_WEEKDAY_MIN:
            method = "repeated the last Actual"
            needed = DAILY_WEEKDAY_MIN - history_count
            action = (
                f"Add at least {needed} more days to reach {DAILY_WEEKDAY_MIN}, "
                f"or {DAILY_SEASONAL_MIN - history_count} more days to reach {DAILY_SEASONAL_MIN}"
            )
        else:
            method = "repeated the latest same weekday"
            action = (
                f"Add at least {DAILY_SEASONAL_MIN - history_count} more days to reach "
                f"{DAILY_SEASONAL_MIN}"
            )
        return (
            f"Daily history has {history_count} days. This run {method}. "
            f"{action} in Associated Data → Volume Input → Daily."
        )
    return (
        "The seasonal model could not produce a usable daily forecast, so this run used "
        "the weekday baseline. Check Daily Volume and run again in "
        "Associated Data → Volume Input → Daily."
    )


def _fit_model(
    model: Any,
    maxiter: int,
    grain: str,
    observations: int,
) -> Any:
    """Fit SARIMAX. The caller falls back to a baseline if the fit fails."""
    try:
        return model.fit(disp=False, maxiter=maxiter)
    except Exception as exc:
        LOGGER.warning(
            "SARIMAX %s fit failed observations=%s error=%s",
            grain,
            observations,
            exc,
        )
        raise


def _periods(rows: Sequence[MonthlyActual | MonthlyFuture]) -> list[pd.Period]:
    return [pd.Period(row.date_month, freq="M") for row in rows]


def _validate_unique(name: str, periods: list[pd.Period]) -> None:
    if len(set(periods)) != len(periods):
        raise ForecastInputError(f"{name} contains duplicate months")


def _validate_contiguous(name: str, periods: list[pd.Period]) -> None:
    _validate_unique(name, periods)
    expected = list(pd.period_range(min(periods), max(periods), freq="M"))
    if sorted(periods) != expected:
        raise ForecastInputError(f"{name} must contain contiguous months")


def _month_end(period: pd.Period) -> date:
    return period.to_timestamp(how="end").normalize().date()


def _month_end_index(periods: list[pd.Period]) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(
        [period.to_timestamp(how="end").normalize() for period in periods]
    )


def _supported_index(index: pd.DatetimeIndex, freq: str) -> pd.Index:
    """Index that statsmodels can forecast.

    A date index is forecastable only when it has a frequency. pandas infers
    one from three or more regular stamps, so one or two months — and any gap —
    have none. ``get_forecast`` then raises
    ``ValueError: No supported index is available``.
    A regular grid keeps that frequency. An irregular grid uses a RangeIndex,
    the supported fallback statsmodels already used internally.
    """
    if len(index) == 0:
        return index
    regular = pd.date_range(start=index[0], periods=len(index), freq=freq)
    if len(regular) == len(index) and bool((regular == index).all()):
        return regular
    return pd.RangeIndex(len(index))


def _align_frame(frame: pd.DataFrame, index: pd.Index) -> pd.DataFrame:
    # equals() ignores frequency, so a month-end index with freq still matches
    # the unstamped copy. Keep the frequency; statsmodels forecasts only then.
    return frame.set_axis(index)


def _monthly_exogenous(
    rows: Sequence[MonthlyActual | MonthlyFuture],
    index: pd.DatetimeIndex,
) -> pd.DataFrame:
    month = index.month.to_numpy(dtype=float)
    return pd.DataFrame(
        {
            "workdays": [float(row.work_days) for row in rows],
            "weekenddays": [float(row.weekend_days) for row in rows],
            "commercial": [float(row.commercial_ratio) for row in rows],
            "m_sin": np.sin(2 * np.pi * month / 12.0),
            "m_cos": np.cos(2 * np.pi * month / 12.0),
        },
        index=index,
        dtype=float,
    )


def forecast_monthly(
    request: MonthlyForecastRequest,
    settings: Settings,
) -> MonthlyForecastResponse:
    started_at = perf_counter()
    history = sorted(request.history, key=lambda row: row.date_month)
    future = sorted(request.future, key=lambda row: row.date_month)
    history_periods = _periods(history)
    future_periods = _periods(future)

    # Like Excel demo: fit only months with Actual (gaps allowed via dropna).
    _validate_unique("history", history_periods)
    _validate_contiguous("future", future_periods)
    if future_periods[0] != history_periods[-1] + 1:
        raise ForecastInputError("future must start in the month after history")

    history_dates = _month_end_index(history_periods)
    future_dates = _month_end_index(future_periods)
    history_index = _supported_index(history_dates, "ME")
    future_index = (
        _supported_index(future_dates, "ME")
        if isinstance(history_index, pd.DatetimeIndex)
        else pd.RangeIndex(len(future_dates))
    )
    target = pd.Series(
        [row.actual_volume for row in history],
        index=history_index,
        dtype=float,
        name="actual_volume",
    )

    method_name = "SARIMAX"
    method_order = MONTHLY_ORDER
    method_seasonal = MONTHLY_SEASONAL_ORDER
    reason = "SEASONAL_MODEL"
    mean: np.ndarray
    lower: np.ndarray
    upper: np.ndarray

    if len(history) < MONTHLY_SEASONAL_MIN:
        reason = "SHORT_HISTORY"
        method_name = "BASELINE"
        method_order = BASELINE_ORDER
        method_seasonal = BASELINE_SEASONAL_ORDER
        mean, lower, upper = _monthly_baseline(history, future)
    else:
        try:
            model = sm.tsa.SARIMAX(
                target,
                exog=_align_frame(_monthly_exogenous(history, history_dates), history_index),
                order=MONTHLY_ORDER,
                seasonal_order=MONTHLY_SEASONAL_ORDER,
                enforce_stationarity=False,
                enforce_invertibility=False,
            )
            result = _fit_model(model, MONTHLY_MAX_ITERATIONS, "monthly", len(history))
            if not result.mle_retvals.get("converged", False):
                LOGGER.warning("SARIMAX monthly optimization did not converge")
            prediction = result.get_forecast(
                steps=len(future),
                exog=_align_frame(_monthly_exogenous(future, future_dates), future_index),
            )
            confidence_interval = prediction.conf_int(alpha=1 - request.confidence_level)
            mean = prediction.predicted_mean.to_numpy(dtype=float)
            lower = confidence_interval.iloc[:, 0].to_numpy(dtype=float)
            upper = confidence_interval.iloc[:, 1].to_numpy(dtype=float)
            if _monthly_unusable(history, mean):
                raise ValueError("monthly SARIMAX result is unusable")
        except Exception as exc:
            LOGGER.warning("Monthly SARIMAX fallback observations=%s error=%s", len(history), exc)
            reason = "FIT_FAILED" if "unusable" not in str(exc) else "UNUSABLE_RESULT"
            method_name = "BASELINE"
            method_order = BASELINE_ORDER
            method_seasonal = BASELINE_SEASONAL_ORDER
            mean, lower, upper = _monthly_baseline(history, future)

    mean, lower, upper = _clip_forecast(mean, lower, upper)

    used_seasonal_naive = len(history) >= MONTHLY_BASELINE_MIN
    return MonthlyForecastResponse(
        forecasts=[
            ForecastPoint(
                date_month=_month_end(period),
                forecast=float(mean[index]),
                lower=float(lower[index]),
                upper=float(upper[index]),
            )
            for index, period in enumerate(future_periods)
        ],
        model=ModelMetadata(
            name=method_name,
            version=settings.model_version,
            order=method_order,
            seasonal_order=method_seasonal,
            training_start=_month_end(history_periods[0]),
            training_end=_month_end(history_periods[-1]),
            observation_count=len(history),
        ),
        confidence_level=request.confidence_level,
        duration_ms=round((perf_counter() - started_at) * 1000),
        reason=reason,
        message=_monthly_message(
            reason,
            len(history),
            float(history[-1].actual_volume),
            used_seasonal_naive,
        ),
    )


def _validate_unique_dates(name: str, dates: list[date]) -> None:
    if len(set(dates)) != len(dates):
        raise ForecastInputError(f"{name} contains duplicate dates")


def _validate_contiguous_dates(name: str, dates: list[date]) -> None:
    _validate_unique_dates(name, dates)
    ordered = sorted(dates)
    expected = [ordered[0] + timedelta(days=offset) for offset in range(len(ordered))]
    if ordered != expected:
        raise ForecastInputError(f"{name} must contain contiguous calendar days")


def _daily_exogenous(
    rows: Sequence[DailyActual | DailyFuture],
    index: pd.DatetimeIndex,
) -> pd.DataFrame:
    day_of_week = index.dayofweek.to_numpy(dtype=float)
    return pd.DataFrame(
        {
            "is_working_day": [1.0 if row.is_working_day else 0.0 for row in rows],
            "is_holiday": [1.0 if row.is_holiday else 0.0 for row in rows],
            "daily_adjustment": [row.daily_adjustment_ratio for row in rows],
            "dow_sin": np.sin(2 * np.pi * day_of_week / 7),
            "dow_cos": np.cos(2 * np.pi * day_of_week / 7),
        },
        index=index,
        dtype=float,
    )


def forecast_daily(
    request: DailyForecastRequest,
    settings: Settings,
) -> DailyForecastResponse:
    started_at = perf_counter()
    history = sorted(request.history, key=lambda row: row.date)
    future = sorted(request.future, key=lambda row: row.date)
    history_dates = [row.date for row in history]
    future_dates = [row.date for row in future]

    _validate_unique_dates("history", history_dates)
    _validate_contiguous_dates("future", future_dates)
    if future_dates[0] != history_dates[-1] + timedelta(days=1):
        raise ForecastInputError("future must start on the day after the last history date")

    history_dates_index = pd.DatetimeIndex(pd.to_datetime(history_dates))
    future_dates_index = pd.DatetimeIndex(pd.to_datetime(future_dates))
    history_index = _supported_index(history_dates_index, "D")
    future_index = (
        _supported_index(future_dates_index, "D")
        if isinstance(history_index, pd.DatetimeIndex)
        else pd.RangeIndex(len(future_dates_index))
    )
    target = pd.Series(
        [row.actual_volume for row in history],
        index=history_index,
        dtype=float,
        name="actual_volume",
    )

    method_name = "SARIMAX"
    method_order = DAILY_ORDER
    method_seasonal = DAILY_SEASONAL_ORDER
    reason = "SEASONAL_MODEL"
    mean: np.ndarray
    lower: np.ndarray
    upper: np.ndarray

    if len(history) < DAILY_SEASONAL_MIN:
        reason = "SHORT_HISTORY"
        method_name = "BASELINE"
        method_order = BASELINE_ORDER
        method_seasonal = BASELINE_SEASONAL_ORDER
        mean, lower, upper = _daily_baseline(history, future)
    else:
        try:
            model = sm.tsa.SARIMAX(
                target,
                exog=_align_frame(_daily_exogenous(history, history_dates_index), history_index),
                order=DAILY_ORDER,
                seasonal_order=DAILY_SEASONAL_ORDER,
                enforce_stationarity=False,
                enforce_invertibility=False,
            )
            result = _fit_model(model, settings.max_model_iterations, "daily", len(history))
            if not result.mle_retvals.get("converged", False):
                LOGGER.warning("SARIMAX daily optimization did not converge")
            prediction = result.get_forecast(
                steps=len(future),
                exog=_align_frame(_daily_exogenous(future, future_dates_index), future_index),
            )
            confidence_interval = prediction.conf_int(alpha=1 - request.confidence_level)
            mean = prediction.predicted_mean.to_numpy(dtype=float)
            lower = confidence_interval.iloc[:, 0].to_numpy(dtype=float)
            upper = confidence_interval.iloc[:, 1].to_numpy(dtype=float)
            if _daily_unusable(history, mean, lower, upper):
                raise ValueError("daily SARIMAX result is unusable")
        except Exception as exc:
            LOGGER.warning("Daily SARIMAX fallback observations=%s error=%s", len(history), exc)
            reason = "FIT_FAILED" if "unusable" not in str(exc) else "UNUSABLE_RESULT"
            method_name = "BASELINE"
            method_order = BASELINE_ORDER
            method_seasonal = BASELINE_SEASONAL_ORDER
            mean, lower, upper = _daily_baseline(history, future)

    mean, lower, upper = _clip_forecast(mean, lower, upper)
    return DailyForecastResponse(
        forecasts=[
            DailyForecastPoint(
                date=day,
                forecast=float(mean[index]),
                lower=float(lower[index]),
                upper=float(upper[index]),
            )
            for index, day in enumerate(future_dates)
        ],
        model=ModelMetadata(
            name=method_name,
            version=settings.model_version,
            order=method_order,
            seasonal_order=method_seasonal,
            training_start=history_dates[0],
            training_end=history_dates[-1],
            observation_count=len(history),
        ),
        confidence_level=request.confidence_level,
        duration_ms=round((perf_counter() - started_at) * 1000),
        reason=reason,
        message=_daily_message(reason, len(history)),
    )
