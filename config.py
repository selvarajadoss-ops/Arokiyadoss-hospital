"""Configuration management for the Hospital Assistance backend."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables."""

    app_name: str = "ArokiyaDoss Hospital PATIENT CARE SYSTEMS"
    base_dir: Path = BASE_DIR
    frontend_dir: Path = BASE_DIR / "frontend"
    db_path: Path = Path(
        os.getenv("HOSPITAL_DB_PATH", str(BASE_DIR / "data" / "hospital.db"))
    )
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "").strip()
    openai_base_url: str = os.getenv("OPENAI_BASE_URL", "").strip()
    openai_chat_model: str = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini").strip()
    openai_embedding_model: str = os.getenv(
        "OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"
    ).strip()
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "").strip()
    gemini_chat_model: str = os.getenv(
        "GEMINI_CHAT_MODEL", "gemini-4-hydrogen"
    ).strip()
    host: str = os.getenv("HOST", "127.0.0.1")
    port: int = int(os.getenv("PORT", "8000"))


settings = Settings()
