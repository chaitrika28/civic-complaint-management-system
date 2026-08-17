"""
Central configuration for the Civic Complaint Management System.
Uses pydantic-settings so every value can be overridden via environment
variables (e.g. in a .env file or container config) without touching code.
"""
from pydantic_settings import BaseSettings, SettingsConfigDict
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    # ---- Database -----------------------------------------------------
    # Example MySQL URL: mysql+pymysql://user:password@localhost:3306/civic_db
    DATABASE_URL: str = "mysql+pymysql://civic_user:civic_pass@localhost:3306/civic_complaints"

    # Fallback so the project can be demoed instantly without a MySQL server.
    # Set USE_SQLITE_FALLBACK=false once a real MySQL instance is configured.
    USE_SQLITE_FALLBACK: bool = True
    SQLITE_URL: str = f"sqlite:///{BASE_DIR / 'data' / 'civic_dev.db'}"

    # ---- Auth --------------------------------------------------------
    # In production, set SECRET_KEY via an environment variable -- never
    # commit a real secret. This default is only for local demo/dev use.
    SECRET_KEY: str = "dev-only-secret-change-this-before-any-real-deployment"
    JWT_ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60 * 12  # 12 hours

    # ---- ML artifact locations -----------------------------------------
    MODELS_DIR: Path = BASE_DIR / "models"
    DEPARTMENT_MODEL_PATH: Path = MODELS_DIR / "department_classifier.joblib"
    PRIORITY_MODEL_PATH: Path = MODELS_DIR / "priority_model.joblib"
    FAISS_INDEX_PATH: Path = MODELS_DIR / "complaint_index.faiss"
    FAISS_METADATA_PATH: Path = MODELS_DIR / "complaint_index_meta.joblib"

    # ---- RAG -------------------------------------------------------------
    EMBEDDING_MODEL_NAME: str = "all-MiniLM-L6-v2"
    RAG_TOP_K: int = 5

    # ---- Departments & priority labels (single source of truth) ---------
    DEPARTMENTS: list[str] = [
        "Water Supply & Sewage",
        "Electricity",
        "Roads & Infrastructure",
        "Sanitation & Waste Management",
        "Public Health",
        "Law & Order / Safety",
        "Parks & Environment",
        "Traffic Management",
    ]
    PRIORITY_LEVELS: list[str] = ["Low", "Medium", "High", "Critical"]

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()
settings.MODELS_DIR.mkdir(parents=True, exist_ok=True)
(BASE_DIR / "data").mkdir(parents=True, exist_ok=True)
