"""Create initial churn prediction schema."""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0001_initial"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "prediction_batches",
        sa.Column("batch_id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("filename", sa.String(255), nullable=False),
        sa.Column("total_records", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("processed_records", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("failed_records", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("status", sa.String(20), nullable=False, server_default="pending"),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("completed_at", sa.DateTime(timezone=True)),
        sa.CheckConstraint("total_records >= 0", name="ck_batch_total_nonnegative"),
        sa.CheckConstraint("processed_records >= 0", name="ck_batch_processed_nonnegative"),
        sa.CheckConstraint("failed_records >= 0", name="ck_batch_failed_nonnegative"),
        sa.CheckConstraint("status IN ('pending', 'processing', 'completed', 'failed')", name="ck_batch_status"),
    )

    op.create_table(
        "model_versions",
        sa.Column("model_version_id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("version", sa.String(64), nullable=False),
        sa.Column("model_name", sa.String(120), nullable=False),
        sa.Column("artifact_path", sa.String(500)),
        sa.Column("metrics", postgresql.JSONB()),
        sa.Column("is_active", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.UniqueConstraint("version", name="uq_model_versions_version"),
    )

    op.create_table(
        "customer_records",
        sa.Column("record_id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("customer_id", sa.String(64)),
        sa.Column("batch_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("prediction_batches.batch_id", ondelete="SET NULL")),
        sa.Column("source", sa.String(20), nullable=False),
        sa.Column("event_id", sa.String(128)),
        sa.Column("row_number", sa.Integer()),
        sa.Column("actual_churn", sa.Boolean()),
        sa.Column("gender", sa.String(20), nullable=False),
        sa.Column("senior_citizen", sa.Integer(), nullable=False),
        sa.Column("partner", sa.String(10), nullable=False),
        sa.Column("dependents", sa.String(10), nullable=False),
        sa.Column("tenure", sa.Integer(), nullable=False),
        sa.Column("phone_service", sa.String(10), nullable=False),
        sa.Column("multiple_lines", sa.String(30), nullable=False),
        sa.Column("internet_service", sa.String(30), nullable=False),
        sa.Column("online_security", sa.String(30), nullable=False),
        sa.Column("online_backup", sa.String(30), nullable=False),
        sa.Column("device_protection", sa.String(30), nullable=False),
        sa.Column("tech_support", sa.String(30), nullable=False),
        sa.Column("streaming_tv", sa.String(30), nullable=False),
        sa.Column("streaming_movies", sa.String(30), nullable=False),
        sa.Column("contract", sa.String(30), nullable=False),
        sa.Column("paperless_billing", sa.String(10), nullable=False),
        sa.Column("payment_method", sa.String(50), nullable=False),
        sa.Column("monthly_charges", sa.Numeric(10, 2), nullable=False),
        sa.Column("total_charges", sa.Numeric(10, 2), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.CheckConstraint("source IN ('batch', 'kafka', 'manual')", name="ck_customer_source"),
        sa.UniqueConstraint("event_id", name="uq_customer_records_event_id"),
    )
    op.create_index("ix_customer_records_customer_id", "customer_records", ["customer_id"])
    op.create_index("ix_customer_records_created_at", "customer_records", ["created_at"])

    op.create_table(
        "predictions",
        sa.Column("prediction_id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("record_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("customer_records.record_id", ondelete="CASCADE"), nullable=False),
        sa.Column("model_version_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("model_versions.model_version_id"), nullable=False),
        sa.Column("predicted_class", sa.String(3), nullable=False),
        sa.Column("churn_probability", sa.Numeric(6, 5), nullable=False),
        sa.Column("predicted_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.CheckConstraint("predicted_class IN ('Yes', 'No')", name="ck_prediction_class"),
        sa.CheckConstraint("churn_probability >= 0 AND churn_probability <= 1", name="ck_prediction_probability"),
    )
    op.create_index("ix_predictions_predicted_at", "predictions", ["predicted_at"])
    op.create_index("ix_predictions_predicted_class", "predictions", ["predicted_class"])


def downgrade() -> None:
    op.drop_table("predictions")
    op.drop_index("ix_customer_records_created_at", table_name="customer_records")
    op.drop_index("ix_customer_records_customer_id", table_name="customer_records")
    op.drop_table("customer_records")
    op.drop_table("model_versions")
    op.drop_table("prediction_batches")
