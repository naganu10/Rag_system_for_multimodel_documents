"""Secrets and endpoints loaded from .env (never committed)."""
from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from eng_rag.config import ROOT


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ROOT / ".env", env_file_encoding="utf-8", extra="ignore", case_sensitive=False
    )

    gemini_api_key: str = Field(validation_alias=AliasChoices("GEMINI_API_KEY"))
    gemini_model: str = Field(default="gemini-2.5-flash", validation_alias=AliasChoices("MODEL", "GEMINI_MODEL"))

    voyage_api_key: str = Field(
        validation_alias=AliasChoices("VOYAGE_API_KEY", "Voyage_embeddings_api_key")
    )

    databricks_host: str | None = Field(default=None, validation_alias=AliasChoices("DATABRICKS_HOST"))
    databricks_token: str | None = Field(default=None, validation_alias=AliasChoices("DATABRICKS_TOKEN"))
    databricks_warehouse_id: str | None = Field(default=None, validation_alias=AliasChoices("DATABRICKS_WAREHOUSE_ID"))
    vs_endpoint: str = Field(default="eng_rag_vs", validation_alias=AliasChoices("VS_ENDPOINT"))

    @property
    def databricks_ready(self) -> bool:
        return bool(self.databricks_host and self.databricks_token and self.databricks_warehouse_id)


def get_settings() -> Settings:
    return Settings()
