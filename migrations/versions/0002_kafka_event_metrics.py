
"""Create Kafka event monitoring table."""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0002_kafka_event_metrics"
down_revision = "0001_initial"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "kafka_event_metrics",
        sa.Column(
            "metric_id",
            postgresql.UUID(as_uuid=True),
            primary_key=True
        ),
        sa.Column("event_id", sa.String(128), nullable=False),
        sa.Column("status", sa.String(20), nullable=False),
        sa.Column("processing_latency_ms", sa.Integer(), nullable=True),
        sa.Column("error_message", sa.String(1000), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False
        ),
    )

    op.create_index(
        "ix_kafka_event_metrics_event_id",
        "kafka_event_metrics",
        ["event_id"]
    )


def downgrade() -> None:
    op.drop_index(
        "ix_kafka_event_metrics_event_id",
        table_name="kafka_event_metrics"
    )
    op.drop_table("kafka_event_metrics")
