import os

from sqlalchemy import create_engine
from sqlalchemy.orm import declarative_base, sessionmaker


# DATABASE_URL tells SQLAlchemy how to connect to PostgreSQL.
# Example:
# postgresql+psycopg2://USER:PASSWORD@localhost:5432/agentproof_db
DATABASE_URL = os.getenv("DATABASE_URL")

if not DATABASE_URL:
    raise RuntimeError(
        "DATABASE_URL environment variable is not set. "
        "Set it before starting the FastAPI app."
    )


# The engine manages the database connection pool.
engine = create_engine(DATABASE_URL, pool_pre_ping=True)


# SessionLocal creates database sessions.
# Each API request gets its own session and closes it when finished.
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


# Base is the parent class for all SQLAlchemy models in this project.
Base = declarative_base()


def get_db():
    """Give one database session to a request, then close it afterward."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
