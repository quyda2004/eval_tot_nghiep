from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorDatabase
from app.core.config import settings

_client: AsyncIOMotorClient = None
_db: AsyncIOMotorDatabase = None


async def init_database() -> bool:
    global _client, _db
    try:
        _client = AsyncIOMotorClient(settings.MONGODB_URL, serverSelectionTimeoutMS=5000)
        await _client.admin.command("ping")
        _db = _client.get_default_database()
        print(f"[cv-service] MongoDB ket noi thanh cong: {settings.MONGODB_URL}")
        print(f"[cv-service] Database: {_db.name}")
        return True
    except Exception as e:
        print(f"[cv-service] MongoDB THAT BAI: {e}")
        _client = None
        _db = None
        return False


async def close_database():
    global _client
    if _client:
        _client.close()


def get_db() -> AsyncIOMotorDatabase:
    return _db


def is_connected() -> bool:
    return _db is not None
