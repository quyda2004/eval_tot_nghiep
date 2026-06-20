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
        print(f"[chat-service] MongoDB OK: {_db.name}")
        return True
    except Exception as e:
        print(f"[chat-service] MongoDB FAIL: {e}")
        _client = None
        _db = None
        return False


async def close_database():
    if _client:
        _client.close()


def get_db() -> AsyncIOMotorDatabase:
    return _db


def is_connected() -> bool:
    return _db is not None
