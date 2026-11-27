from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    api_key: str = "change-me"
    database_url: str = "sqlite:///./data/alpr.db"
    mock_models: bool = True
    mock_ocr: bool | None = None
    device: str = "auto"
    vehicle_model_path: str = "models/vehicle_detector.pt"
    plate_model_path: str = "models/plate_detector.pt"
    enhancement_config_path: str = "models/enhancement_config.json"
    ocr_backend: str = "tesseract"
    tesseract_languages: str = "ara+eng"
    tesseract_cmd: str = ""
    vehicle_conf: float = 0.35
    plate_conf: float = 0.30
    max_upload_mb: int = 20
    max_concurrent_inferences: int = 1
    alert_cooldown_seconds: int = 60
    alert_sound_default: bool = False
    notify_min_severity: str = "low"
    notify_webhook_url: str = ""
    notify_email_enabled: bool = False
    notify_telegram_bot_token: str = ""
    notify_telegram_chat_id: str = ""


settings = Settings()
