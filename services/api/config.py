"""Configuration using Pydantic v2 Settings (Skill 1)."""
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql+asyncpg://mmuser:mmpassword@postgres:5432/multimodal_db"
    chroma_host: str = "chromadb"
    chroma_port: int = 8000
    agents_url: str = "http://agents:8002"
    mlflow_tracking_uri: str = "http://mlflow:5000"
    upload_dir: Path = Path("/app/uploads")

    def model_post_init(self, __context):
        self.upload_dir.mkdir(parents=True, exist_ok=True)


settings = Settings()
