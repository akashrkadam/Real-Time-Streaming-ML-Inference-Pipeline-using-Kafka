"""Database models for batch, customer snapshots, predictions and model versions."""
import uuid
from datetime import datetime
from decimal import Decimal

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    String,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.database.connection import Base


class PredictionBatch(Base):
    __tablename__ = "prediction_batches"
    __table_args__ = (
        CheckConstraint("total_records >= 0", name="ck_batch_total_nonnegative"),
        CheckConstraint("processed_records >= 0", name="ck_batch_processed_nonnegative"),
        CheckConstraint("failed_records >= 0", name="ck_batch_failed_nonnegative"),
        CheckConstraint(
            "status IN ('pending', 'processing', 'completed', 'failed')",
            name="ck_batch_status",
        ),
    )

    batch_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    total_records: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    processed_records: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    failed_records: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="pending")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    records: Mapped[list["CustomerRecord"]] = relationship(back_populates="batch")


class CustomerRecord(Base):
    """Immutable input snapshot used for one prediction event."""
    __tablename__ = "customer_records"
    __table_args__ = (
        CheckConstraint("source IN ('batch', 'kafka', 'manual')", name="ck_customer_source"),
        Index("ix_customer_records_customer_id", "customer_id"),
        Index("ix_customer_records_created_at", "created_at"),
        UniqueConstraint("event_id", name="uq_customer_records_event_id"),
    )

    record_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    customer_id: Mapped[str | None] = mapped_column(String(64))
    batch_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("prediction_batches.batch_id", ondelete="SET NULL")
    )
    source: Mapped[str] = mapped_column(String(20), nullable=False)
    event_id: Mapped[str | None] = mapped_column(String(128))
    row_number: Mapped[int | None] = mapped_column(Integer)
    actual_churn: Mapped[bool | None] = mapped_column(Boolean)

    # Original 19 model features. Names are normalized to snake_case in SQL.
    gender: Mapped[str] = mapped_column(String(20), nullable=False)
    senior_citizen: Mapped[int] = mapped_column(Integer, nullable=False)
    partner: Mapped[str] = mapped_column(String(10), nullable=False)
    dependents: Mapped[str] = mapped_column(String(10), nullable=False)
    tenure: Mapped[int] = mapped_column(Integer, nullable=False)
    phone_service: Mapped[str] = mapped_column(String(10), nullable=False)
    multiple_lines: Mapped[str] = mapped_column(String(30), nullable=False)
    internet_service: Mapped[str] = mapped_column(String(30), nullable=False)
    online_security: Mapped[str] = mapped_column(String(30), nullable=False)
    online_backup: Mapped[str] = mapped_column(String(30), nullable=False)
    device_protection: Mapped[str] = mapped_column(String(30), nullable=False)
    tech_support: Mapped[str] = mapped_column(String(30), nullable=False)
    streaming_tv: Mapped[str] = mapped_column(String(30), nullable=False)
    streaming_movies: Mapped[str] = mapped_column(String(30), nullable=False)
    contract: Mapped[str] = mapped_column(String(30), nullable=False)
    paperless_billing: Mapped[str] = mapped_column(String(10), nullable=False)
    payment_method: Mapped[str] = mapped_column(String(50), nullable=False)
    monthly_charges: Mapped[Decimal] = mapped_column(Numeric(10, 2), nullable=False)
    total_charges: Mapped[Decimal] = mapped_column(Numeric(10, 2), nullable=False)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    batch: Mapped[PredictionBatch | None] = relationship(back_populates="records")
    predictions: Mapped[list["Prediction"]] = relationship(back_populates="record", cascade="all, delete-orphan")


class ModelVersion(Base):
    __tablename__ = "model_versions"
    __table_args__ = (UniqueConstraint("version", name="uq_model_versions_version"),)

    model_version_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    version: Mapped[str] = mapped_column(String(64), nullable=False)
    model_name: Mapped[str] = mapped_column(String(120), nullable=False)
    artifact_path: Mapped[str | None] = mapped_column(String(500))
    metrics: Mapped[dict | None] = mapped_column(JSONB)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, server_default=text("false"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    predictions: Mapped[list["Prediction"]] = relationship(back_populates="model_version")


class Prediction(Base):
    __tablename__ = "predictions"
    __table_args__ = (
        CheckConstraint("predicted_class IN ('Yes', 'No')", name="ck_prediction_class"),
        CheckConstraint("churn_probability >= 0 AND churn_probability <= 1", name="ck_prediction_probability"),
        Index("ix_predictions_predicted_at", "predicted_at"),
        Index("ix_predictions_predicted_class", "predicted_class"),
    )

    prediction_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    record_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("customer_records.record_id", ondelete="CASCADE"), nullable=False
    )
    model_version_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("model_versions.model_version_id"), nullable=False
    )
    predicted_class: Mapped[str] = mapped_column(String(3), nullable=False)
    churn_probability: Mapped[Decimal] = mapped_column(Numeric(6, 5), nullable=False)
    predicted_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    record: Mapped[CustomerRecord] = relationship(back_populates="predictions")
    model_version: Mapped[ModelVersion] = relationship(back_populates="predictions")
class KafkaEventMetric(Base):
    __tablename__ = "kafka_event_metrics"

    metric_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )

    event_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    status: Mapped[str] = mapped_column(String(20), nullable=False)
    # produced, consumed, duplicate, failed

    processing_latency_ms: Mapped[int | None] = mapped_column(Integer)
    error_message: Mapped[str | None] = mapped_column(String(1000))

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )