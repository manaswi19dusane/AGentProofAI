from collections.abc import AsyncIterator
from functools import lru_cache

from fastapi import HTTPException
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase

from app.config import environment


class Base(DeclarativeBase):
    pass


def database_url(value: str | None = None):
    url = make_url(value or environment().get("DATABASE_URL") or "")
    if url.get_backend_name() == "postgresql":
        # Accept the old psycopg2 URL spelling during upgrades.
        url = url.set(drivername="postgresql+asyncpg")
        if "sslmode" in url.query and "ssl" not in url.query:
            url = url.update_query_dict({"ssl": url.query["sslmode"]}).difference_update_query(["sslmode"])
        return url
    if url.get_backend_name() == "sqlite":
        return url.set(drivername="sqlite+aiosqlite")
    raise ValueError("DATABASE_URL must use PostgreSQL or test SQLite.")


def make_engine(value: str | None = None):
    url = database_url(value)
    config = environment()
    options = {"pool_pre_ping": True, "hide_parameters": True}
    if url.get_backend_name() == "postgresql":
        size = int(config.get("DATABASE_POOL_SIZE") or 5)
        overflow = int(config.get("DATABASE_MAX_OVERFLOW") or 10)
        if size < 1 or overflow < 0:
            raise ValueError("Invalid database pool settings.")
        server_settings = {"timezone": "UTC"}
        if search_path := url.query.get("search_path"):
            server_settings["search_path"] = search_path
            url = url.difference_update_query(["search_path"])
        options.update(pool_size=size, max_overflow=overflow, pool_timeout=5,
                       connect_args={"timeout": 5, "server_settings": server_settings})
    return create_async_engine(url, **options)


@lru_cache(maxsize=1)
def get_engine():
    return make_engine()


def session_factory(engine=None):
    return async_sessionmaker(engine if engine is not None else get_engine(), expire_on_commit=False)


async def get_db() -> AsyncIterator[AsyncSession]:
    try:
        sessions = session_factory()
    except (ValueError, TypeError) as exc:
        raise HTTPException(503, "Database unavailable.") from exc
    async with sessions() as session:
        yield session


async def close_database() -> None:
    if get_engine.cache_info().currsize:
        await get_engine().dispose()
        get_engine.cache_clear()
