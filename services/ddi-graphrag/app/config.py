from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
CYPHER_DIR = BASE_DIR / "cypher"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "password123"
    neo4j_database: str = "neo4j"

    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:7b"

    app_host: str = "0.0.0.0"
    app_port: int = 8000

    curated_dataset_path: Path = DATA_DIR / "tw_nhi_drugs_curated.json"
    sample_csv_path: Path = DATA_DIR / "sample_nhi_open_data.csv"


settings = Settings()
