"""Persistent storage for predictions.

Uses PostgreSQL in Docker Compose / Kubernetes (DATABASE_URL), and falls back
to a local SQLite file so the API also runs without a database server.
"""
import os
from datetime import datetime, timezone

from sqlalchemy import JSON, Boolean, DateTime, Float, Integer, String, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./predictions.db")

engine = create_engine(
    DATABASE_URL,
    pool_pre_ping=True,
    connect_args={"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {},
)
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)


class Base(DeclarativeBase):
    pass


class PredictionRecord(Base):
    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), index=True
    )
    customer_id: Mapped[str | None] = mapped_column(String(64), index=True, nullable=True)
    churn_probability: Mapped[float] = mapped_column(Float)
    will_churn: Mapped[bool] = mapped_column(Boolean)
    risk_level: Mapped[str] = mapped_column(String(10))
    model_version: Mapped[str] = mapped_column(String(64))
    source: Mapped[str] = mapped_column(String(10))  # single | batch | csv
    features: Mapped[dict] = mapped_column(JSON)


def init_db() -> None:
    Base.metadata.create_all(engine)
