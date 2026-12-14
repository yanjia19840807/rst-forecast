# RST Forecast

Python forecasting service for the Right Sizing Tool. The service exposes a
synchronous SARIMAX API and is called by `rst-api`; browsers must not call it
directly.

## Requirements

- Python 3.12
- [uv](https://docs.astral.sh/uv/)

## Local development

```sh
uv sync
uv run uvicorn rst_forecast.main:app --reload
```

The service listens on `http://localhost:8000`.

- Health: `GET /health`
- OpenAPI UI: `GET /docs`
- Monthly forecast: `POST /api/v1/forecasts/monthly` — SARIMAX `(1,1,1)×(1,1,1,12)`
- Daily forecast: `POST /api/v1/forecasts/daily` — SARIMAX `(1,1,1)×(1,1,1,7)`

### Authentication

When `FORECAST_API_KEY` is set, all routes except `GET /health` require header
`X-API-Key` with the same value. `rst-api` reads the same variable and sends it
on each call. Leave the key blank for local development.

Tracebacks are not controlled here. When rst-api has `app.errors.expose-stacktrace`
enabled, it sends `X-Rst-Expose-Errors: true` and an unhandled error returns HTTP 500
JSON with `detail` and `trace`. Without that header the response stays
`Internal Server Error` with no traceback.

Monthly history: months with Actual (gaps allowed). Future: contiguous months
after the last history month. Daily history: days with Actual (gaps allowed).
Future: contiguous calendar days after the last history date; caller supplies
working-day, holiday, and daily adjustment features. Monthly future supplies
work days, weekend days, and commercial ratio.

## Quality checks

```sh
uv run ruff format --check .
uv run ruff check .
uv run mypy
uv run pytest
```

Upgrade dependencies intentionally and commit the updated lock file:

```sh
uv lock --upgrade
uv sync
```

## Container

```sh
docker build -t rst-forecast .
docker run --rm -p 8000:8000 rst-forecast
```
