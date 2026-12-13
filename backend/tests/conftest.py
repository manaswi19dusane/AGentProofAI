import asyncio

import pytest
from sqlalchemy.pool import NullPool

from app.db import models
from app.db.database import Base, database_url, session_factory
from sqlalchemy.ext.asyncio import create_async_engine


@pytest.fixture
def sqlite_database(monkeypatch, tmp_path):
    url = f"sqlite+aiosqlite:///{(tmp_path / 'test.sqlite').as_posix()}"
    monkeypatch.setenv("DATABASE_URL", url)
    # The fixtures run in a different loop from FastAPI's TestClient.
    engine = create_async_engine(database_url(url), poolclass=NullPool)

    async def prepare():
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)

    asyncio.run(prepare())
    yield session_factory(engine)
    asyncio.run(engine.dispose())
