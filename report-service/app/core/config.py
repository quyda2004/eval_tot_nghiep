import os
from dotenv import load_dotenv

load_dotenv()


class Settings:
    MONGODB_URL:    str = os.getenv("MONGODB_URL",    "mongodb://localhost:27017/transportation_system")
    CV_SERVICE_URL: str = os.getenv("CV_SERVICE_URL", "http://localhost:8007")


settings = Settings()

SERVICE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REPORTS_DIR = os.path.join(SERVICE_DIR, "reports")
TEMPLATES_DIR = os.path.join(SERVICE_DIR, "templates")
os.makedirs(REPORTS_DIR, exist_ok=True)
