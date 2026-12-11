from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "RST Forecast"
    app_version: str = "1.0.0-uat.1"
    log_level: str = "INFO"
    model_version: str = "sarimax-1.2"
    max_model_iterations: int = 100
    # Shared name with rst-api. When non-empty, require matching X-API-Key except on /health.
    api_key: str = Field(default="", validation_alias="FORECAST_API_KEY")
    # Dev and UAT only. Unhandled errors then include the traceback in the JSON body.
    expose_errors: bool = False

    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="RST_FORECAST_",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()
