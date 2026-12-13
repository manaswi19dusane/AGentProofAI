import asyncio

from alembic import context
from sqlalchemy.engine import Connection

from app.db import models
from app.evaluation import models as evaluation_models
from app.db.database import Base, database_url, make_engine

target_metadata = Base.metadata


def configure(connection: Connection):
    context.configure(connection=connection, target_metadata=target_metadata, compare_type=True,
                      compare_server_default=True)
    with context.begin_transaction():
        context.run_migrations()


async def online():
    engine = make_engine(context.config.attributes.get("database_url"))
    try:
        async with engine.connect() as connection:
            await connection.run_sync(configure)
    finally:
        await engine.dispose()


if context.is_offline_mode():
    context.configure(url=database_url(context.config.attributes.get("database_url")), target_metadata=target_metadata,
                      literal_binds=True, dialect_opts={"paramstyle": "named"})
    with context.begin_transaction():
        context.run_migrations()
else:
    asyncio.run(online())
