import os
from dotenv import load_dotenv

load_dotenv()


class Settings:
    ANTHROPIC_API_KEY: str = os.getenv("ANTHROPIC_API_KEY", "")
    MONGODB_URL: str       = os.getenv("MONGODB_URL", "mongodb://localhost:27017/transportation_system")
    CV_SERVICE_URL: str     = os.getenv("CV_SERVICE_URL", "http://localhost:8007")
    REPORT_SERVICE_URL: str = os.getenv("REPORT_SERVICE_URL", "http://localhost:8009")
    LLM_MODEL: str          = os.getenv("LLM_MODEL", "claude-sonnet-4-6")
    LLM_MAX_TOKENS: int    = int(os.getenv("LLM_MAX_TOKENS", "2048"))


settings = Settings()
