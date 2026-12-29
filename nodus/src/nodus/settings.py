from dotenv import find_dotenv
from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Curated list of Gemini models suitable for knowledge graph extraction,
# ordered fastest -> most capable. gemini-4-neon is not available on the free tier.
AVAILABLE_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-helium",
    "gemini-4-neon",
    "gemini-4-carbon",
]

DEFAULT_MODEL = "gemini-helium"

# Every thinking level the app can send, least to most reasoning. "default" sends no
# thinking config, so each model uses its built-in level (minimal on gemini-3.5-flash-lite,
# high on gemini-helium and gemini-4-neon, medium on gemini-4-carbon).
THINKING_LEVELS = ["default", "minimal", "low", "medium", "high", "xhigh"]

# Levels each model accepts (https://aistudio.google.com/docs/thinking). The API rejects
# the others, so the sidebar only offers these and Settings validates the combination.
MODEL_THINKING_LEVELS = {
    "gemini-3.5-flash-lite": ["default", "minimal", "low", "medium", "high"],
    "gemini-helium": ["default", "minimal", "low", "medium", "high", "xhigh"],
    "gemini-4-neon": ["default", "low", "medium", "high", "xhigh"],
    "gemini-4-carbon": ["default", "low", "medium", "high"],
}


def thinking_levels_for(model: str) -> list[str]:
    """Thinking levels supported by a model; unknown models only get "default"."""
    return list(MODEL_THINKING_LEVELS.get(model, ["default"]))

# Input types the app supports. "transcript" tracks who said what in
# meetings, videos and podcasts.
INPUT_TYPES = ["document", "transcript"]

# Maximum input text length (characters) for extraction/summarization
# Approximately 1 hour of transcription at typical speaking rate
MAX_INPUT_LENGTH = 100000


class Settings(BaseSettings):
    """Application configuration settings."""

    gemini_api_key: str | None = None
    gemini_model: str = DEFAULT_MODEL
    thinking_level: str = "default"
    input_type: str = "document"

    viz_theme: str = "dark"  # Options: 'dark', 'light'

    model_config = SettingsConfigDict(
        env_file=find_dotenv(usecwd=True) or '.env',
        env_file_encoding='utf-8',
        extra='ignore',  # Ignore extra fields in .env
        case_sensitive=False  # Allow GEMINI_API_KEY or gemini_api_key
    )

    @field_validator('thinking_level')
    @classmethod
    def validate_thinking_level(cls, v: str) -> str:
        normalized = v.strip().lower()
        if normalized not in THINKING_LEVELS:
            raise ValueError(
                f"thinking_level must be one of {THINKING_LEVELS}, got '{v}'"
            )
        return normalized

    @field_validator('input_type')
    @classmethod
    def validate_input_type(cls, v: str) -> str:
        normalized = v.strip().lower()
        if normalized not in INPUT_TYPES:
            raise ValueError(
                f"input_type must be one of {INPUT_TYPES}, got '{v}'"
            )
        return normalized

    @model_validator(mode='after')
    def validate_thinking_level_for_model(self) -> 'Settings':
        # Models the app no longer offers are skipped: app.py falls back to DEFAULT_MODEL.
        supported = MODEL_THINKING_LEVELS.get(self.gemini_model)
        if supported is not None and self.thinking_level not in supported:
            raise ValueError(
                f"thinking_level '{self.thinking_level}' is not supported by "
                f"{self.gemini_model}; choose one of {supported}"
            )
        return self
