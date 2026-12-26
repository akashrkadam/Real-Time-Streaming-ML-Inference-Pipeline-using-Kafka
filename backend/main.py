import os
from dotenv import load_dotenv

load_dotenv()
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sklearn.metrics import roc_auc_score
from sqlalchemy import text, func, case
from sqlalchemy.orm import Session
from fastapi import Depends, HTTPException
from backend.database.connection import get_db
from backend.services.batch_prediction import run_batch_prediction
import ssl
import time
import csv
import io

from fastapi.responses import StreamingResponse
import traceback
from datetime import datetime, timezone
from kafka import KafkaProducer
import json
import time
import uuid
import socket
from backend.database.models import (
    Prediction,
    CustomerRecord,
    ModelVersion,
    PredictionBatch,
    KafkaEventMetric,
)
from scipy.stats import chi2_contingency, mannwhitneyu
BOOTSTRAP_SERVERS = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "kafka:9092")
app = FastAPI()
os.makedirs("results", exist_ok=True)
# ---------------- CORS ---------------- #

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------- Kafka ---------------- #

TOPIC_NAME = "customer-churn"
BOOTSTRAP_SERVERS = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "kafka:9092")
KAFKA_USER = os.getenv("KAFKA_USERNAME")
KAFKA_PASS = os.getenv("KAFKA_PASSWORD")

producer = None

def get_kafka_producer():
    global producer

    if producer is not None:
        return producer

    kafka_kwargs = {
         "bootstrap_servers": BOOTSTRAP_SERVERS,
        "value_serializer": lambda v: json.dumps(v).encode("utf-8"),
        "max_block_ms": 10000,
    }

    if KAFKA_USER and KAFKA_PASS:
        context = ssl.create_default_context(
            cafile=os.getenv("KAFKA_CA_PATH", "cert/ca.pem")
        )
        kafka_kwargs.update({
            "security_protocol": "SASL_SSL",
            "sasl_mechanism": "SCRAM-SHA-256",
            "sasl_plain_username": KAFKA_USER,
            "sasl_plain_password": KAFKA_PASS,
            "ssl_context": context,
        })

    try:
        producer = KafkaProducer(**kafka_kwargs)
        print("Kafka Producer connected successfully!")
        return producer
    except Exception as exc:
        print(f"Kafka connection failed: {exc}")
        raise HTTPException(
            status_code=503,
            detail="Kafka is unavailable. Batch prediction remains available."
        ) from exc

@app.get("/debug/kafka")
def debug_kafka():
    result = {
        "bootstrap_server": BOOTSTRAP_SERVERS,
        "username_configured": bool(KAFKA_USER),
        "password_configured": bool(KAFKA_PASS),
    }

    try:
        host, port = BOOTSTRAP_SERVERS.rsplit(":", 1)
        port = int(port)

        result["dns"] = socket.gethostbyname_ex(host)[2]

        with socket.create_connection((host, port), timeout=10):
            result["tcp"] = "SUCCESS"

        if not KAFKA_USER or not KAFKA_PASS:
            result["kafka"] = "Credentials missing"
            return result

        test_producer = KafkaProducer(
            bootstrap_servers=BOOTSTRAP_SERVERS,
            security_protocol="SASL_SSL",
            sasl_mechanism="SCRAM-SHA-256",
            sasl_plain_username=KAFKA_USER,
            sasl_plain_password=KAFKA_PASS,
            ssl_context=ssl.create_default_context(
                cafile=os.getenv("KAFKA_CA_PATH", "cert/ca.pem")
            ),
            
            request_timeout_ms=10000,
        )

        try:
            partitions = test_producer.partitions_for(TOPIC_NAME)
            result["kafka"] = "SUCCESS"
            result["topic_partitions"] = (
                sorted(partitions) if partitions else []
            )
        finally:
            test_producer.close(timeout=5)

    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {str(exc)}"

    return result

# ---------------- Schema ---------------- #

class CustomerData(BaseModel):
    customer_id: str | None = None
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float

# ---------------- Routes ---------------- #
@app.post("/predict/batch")
async def predict_batch(
    file: UploadFile = File(...),
    db: Session = Depends(get_db)
):
    """Process CSV incrementally and persist the batch atomically."""
    if os.getenv("BATCH_PREDICTION_ENABLED", "true").lower() != "true":
        raise HTTPException(
            status_code=503,
            detail=(
                "Batch prediction is temporarily unavailable due to "
                "memory constraints. Please try again later."
            )
        )

    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a .csv file."
        )

    try:
        # Check upload size without loading the file into memory.
        file.file.seek(0, 2)
        file_size = file.file.tell()
        file.file.seek(0)

        if file_size > 20 * 1024 * 1024:
            raise HTTPException(
                status_code=400,
                detail="CSV exceeds the 20 MB upload limit."
            )

        result = run_batch_prediction(
            db,
            file.filename,
            file.file
        )
        db.commit()
        return result

    except HTTPException:
        db.rollback()
        raise

    except ValueError as exc:
        db.rollback()
        raise HTTPException(
            status_code=400,
            detail=str(exc)
        ) from exc

    except Exception as exc:
        db.rollback()
        raise HTTPException(
            status_code=500,
            detail="Batch prediction failed. Check backend logs."
        ) from exc

    finally:
        await file.close()


@app.get("/batches")
def get_batch_history(db: Session = Depends(get_db)):
    """Return historical batch metadata, newest first."""

    try:
        batches = (
            db.query(PredictionBatch)
            .filter(PredictionBatch.status == "completed")
            .order_by(
                PredictionBatch.created_at.desc(),
                PredictionBatch.batch_id.desc()
            )
            .limit(5)
            .all()
        )
        return {
            "status": "success",
            "total_batches": len(batches),
            "batches": [
                {
                    "batch_id": str(batch.batch_id),
                    "filename": batch.filename,
                    "total_records": batch.total_records,
                    "processed_records": batch.processed_records,
                    "failed_records": batch.failed_records,
                    "status": batch.status,
                    "created_at": (
                        batch.created_at.isoformat()
                        if batch.created_at else None
                    ),
                    "completed_at": (
                        batch.completed_at.isoformat()
                        if batch.completed_at else None
                    ),
                }
                for batch in batches
            ],
        }

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Could not retrieve batch history."
        ) from exc


@app.get("/batches/{batch_id}/results")
def get_batch_results(
    batch_id: uuid.UUID,
    db: Session = Depends(get_db),
    limit: int = 100,
    offset: int = 0,
):
    """Retrieve a page of individual predictions for a completed batch."""

    if limit < 1 or limit > 500:
        raise HTTPException(
            status_code=400,
            detail="Limit must be between 1 and 500."
        )

    if offset < 0:
        raise HTTPException(
            status_code=400,
            detail="Offset cannot be negative."
        )

    try:
        batch = (
            db.query(PredictionBatch)
            .filter(PredictionBatch.batch_id == batch_id)
            .first()
        )

        if batch is None:
            raise HTTPException(
                status_code=404,
                detail="Batch not found."
            )

        total_records = (
            db.query(func.count(CustomerRecord.record_id))
            .join(
                Prediction,
                CustomerRecord.record_id == Prediction.record_id
            )
            .filter(
                CustomerRecord.batch_id == batch_id,
                CustomerRecord.source == "batch"
            )
            .scalar()
        ) or 0

        rows = (
            db.query(
                CustomerRecord.customer_id,
                CustomerRecord.row_number,
                CustomerRecord.actual_churn,
                Prediction.predicted_class,
                Prediction.churn_probability,
                Prediction.predicted_at,
                ModelVersion.version.label("model_version"),
            )
            .join(
                Prediction,
                CustomerRecord.record_id == Prediction.record_id
            )
            .join(
                ModelVersion,
                Prediction.model_version_id == ModelVersion.model_version_id
            )
            .filter(
                CustomerRecord.batch_id == batch_id,
                CustomerRecord.source == "batch"
            )
            .order_by(CustomerRecord.row_number.asc())
            .offset(offset)
            .limit(limit)
            .all()
        )

        results = [
            {
                "customer_id": row.customer_id,
                "row_number": row.row_number,
                "predicted_churn": row.predicted_class,
                "churn_probability": round(
                    float(row.churn_probability) * 100, 2
                ),
                "actual_churn": (
                    None if row.actual_churn is None
                    else "Yes" if row.actual_churn
                    else "No"
                ),
                "model_version": row.model_version,
                "predicted_at": (
                    row.predicted_at.isoformat()
                    if row.predicted_at else None
                ),
            }
            for row in rows
        ]

        return {
            "status": "success",
            "batch_id": str(batch.batch_id),
            "filename": batch.filename,
            "total_records": total_records,
            "returned_records": len(results),
            "limit": limit,
            "offset": offset,
            "has_more": offset + len(results) < total_records,
            "results": results,
        }

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Could not retrieve batch predictions."
        ) from exc

@app.get("/batches/{batch_id}/export")
def export_batch_csv(
    batch_id: uuid.UUID,
    db: Session = Depends(get_db)
):
    """Stream batch prediction results as CSV in chunks."""

    batch = db.query(PredictionBatch).filter(
        PredictionBatch.batch_id == batch_id
    ).first()

    if not batch:
        raise HTTPException(status_code=404, detail="Batch not found.")

    def generate_csv():
        buffer = io.StringIO()
        writer = csv.writer(buffer)

        writer.writerow([
            "customer_id",
            "row_number",
            "predicted_churn",
            "churn_probability",
            "actual_churn",
            "model_version",
            "predicted_at",
        ])

        yield buffer.getvalue()
        buffer.seek(0)
        buffer.truncate(0)

        last_row = 0
        chunk_size = 250

        while True:
            rows = (
                db.query(
                    CustomerRecord.customer_id,
                    CustomerRecord.row_number,
                    Prediction.predicted_class,
                    Prediction.churn_probability,
                    CustomerRecord.actual_churn,
                    ModelVersion.version,
                    Prediction.predicted_at,
                )
                .join(
                    Prediction,
                    Prediction.record_id == CustomerRecord.record_id
                )
                .outerjoin(
                    ModelVersion,
                    Prediction.model_version_id == ModelVersion.model_version_id
                )
                .filter(
                    CustomerRecord.batch_id == batch_id,
                    CustomerRecord.source == "batch",
                    CustomerRecord.row_number > last_row,
                )
                .order_by(CustomerRecord.row_number.asc())
                .limit(chunk_size)
                .all()
            )

            if not rows:
                break

            for row in rows:
                writer.writerow([
                    row.customer_id,
                    row.row_number,
                    row.predicted_class,
                    round(float(row.churn_probability) * 100, 2)
                    if row.churn_probability is not None else None,
                    "Yes" if row.actual_churn is True
                    else "No" if row.actual_churn is False else "",
                    row.version,
                    row.predicted_at.isoformat()
                    if row.predicted_at else "",
                ])

                yield buffer.getvalue()
                buffer.seek(0)
                buffer.truncate(0)

            last_row = rows[-1].row_number

    return StreamingResponse(
        generate_csv(),
        media_type="text/csv",
        headers={
            "Content-Disposition": (
                f'attachment; filename="batch_{batch_id}_predictions.csv"'
            )
        },
    )
@app.get("/batches/{batch_id}/analytics")
def get_batch_analytics(
    batch_id: uuid.UUID,
    db: Session = Depends(get_db),
):
    """Calculate full-batch analytics without returning individual records."""

    try:
        batch = (
            db.query(PredictionBatch)
            .filter(PredictionBatch.batch_id == batch_id)
            .first()
        )

        if batch is None:
            raise HTTPException(
                status_code=404,
                detail="Batch not found."
            )

        # Aggregate prediction counts and labelled evaluation counts.
        aggregate = (
            db.query(
                func.count(CustomerRecord.record_id).label("total"),
                func.sum(
                    case(
                        (Prediction.predicted_class == "Yes", 1),
                        else_=0
                    )
                ).label("predicted_yes"),
                func.sum(
                    case(
                        (CustomerRecord.actual_churn.isnot(None), 1),
                        else_=0
                    )
                ).label("evaluated"),
                func.sum(
                    case(
                        (
                            (CustomerRecord.actual_churn == True)
                            & (Prediction.predicted_class == "Yes"),
                            1
                        ),
                        else_=0
                    )
                ).label("tp"),
                func.sum(
                    case(
                        (
                            (CustomerRecord.actual_churn == False)
                            & (Prediction.predicted_class == "Yes"),
                            1
                        ),
                        else_=0
                    )
                ).label("fp"),
                func.sum(
                    case(
                        (
                            (CustomerRecord.actual_churn == True)
                            & (Prediction.predicted_class == "No"),
                            1
                        ),
                        else_=0
                    )
                ).label("fn"),
                func.sum(
                    case(
                        (
                            (CustomerRecord.actual_churn == False)
                            & (Prediction.predicted_class == "No"),
                            1
                        ),
                        else_=0
                    )
                ).label("tn"),
                func.sum(
                    case(
                        (CustomerRecord.actual_churn == True, 1),
                        else_=0
                    )
                ).label("actual_yes"),
            )
            .join(
                Prediction,
                CustomerRecord.record_id == Prediction.record_id
            )
            .filter(
                CustomerRecord.batch_id == batch_id,
                CustomerRecord.source == "batch"
            )
            .one()
        )

        total = int(aggregate.total or 0)
        evaluated = int(aggregate.evaluated or 0)

        tp = int(aggregate.tp or 0)
        fp = int(aggregate.fp or 0)
        fn = int(aggregate.fn or 0)
        tn = int(aggregate.tn or 0)

        predicted_rate = (
            int(aggregate.predicted_yes or 0) / total * 100
            if total else None
        )

        actual_rate = (
            int(aggregate.actual_yes or 0) / evaluated * 100
            if evaluated else None
        )

        accuracy = (
            (tp + tn) / evaluated
            if evaluated else None
        )

        precision = (
            tp / (tp + fp)
            if (tp + fp) else 0.0
        ) if evaluated else None

        recall = (
            tp / (tp + fn)
            if (tp + fn) else 0.0
        ) if evaluated else None

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision is not None
            and recall is not None
            and (precision + recall) > 0
            else 0.0 if evaluated else None
        )

        specificity = (
            tn / (tn + fp)
            if (tn + fp) else 0.0
        ) if evaluated else None

        # Fetch only labelled probabilities for exact ROC-AUC.
        probability_rows = (
            db.query(
                CustomerRecord.actual_churn,
                Prediction.churn_probability
            )
            .join(
                Prediction,
                CustomerRecord.record_id == Prediction.record_id
            )
            .filter(
                CustomerRecord.batch_id == batch_id,
                CustomerRecord.source == "batch",
                CustomerRecord.actual_churn.isnot(None)
            )
            .order_by(CustomerRecord.row_number.asc())
            .all()
        )

        roc_auc = None

        if probability_rows:
            y_true = [
                1 if row.actual_churn else 0
                for row in probability_rows
            ]

            probabilities = [
                float(row.churn_probability)
                for row in probability_rows
            ]

            if len(set(y_true)) == 2:
                roc_auc = float(
                    roc_auc_score(y_true, probabilities)
                )

        return {
            "status": "success",
            "batch_id": str(batch.batch_id),
            "filename": batch.filename,
            "total_records": total,
            "evaluated_records": evaluated,
            "actual_churn_rate": actual_rate,
            "predicted_churn_rate": predicted_rate,
            "metrics": {
                "Accuracy": accuracy,
                "Precision": precision,
                "Recall": recall,
                "F1-Score": f1,
                "Specificity": specificity,
                "ROC-AUC": roc_auc,
            },
            "confusion_matrix": {
                "true_positive": tp,
                "false_positive": fp,
                "false_negative": fn,
                "true_negative": tn,
            },
        }

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Could not calculate batch analytics."
        ) from exc


@app.get("/")
def home():
    return {"message": "Streaming Backend Running"}


@app.post("/predict")
def predict(data: CustomerData, db: Session = Depends(get_db)):
    event_id = str(uuid.uuid4())

    try:
        kafka_producer = get_kafka_producer()

        payload = data.model_dump()
        payload["event_id"] = event_id
        payload["event_created_at"] = datetime.now(timezone.utc).isoformat()
        # Send and wait for broker acknowledgement
        future = kafka_producer.send(TOPIC_NAME, value=payload)
        future.get(timeout=15)

        # Record successful production
        db.add(
            KafkaEventMetric(
                event_id=event_id,
                status="produced",
            )
        )
        db.commit()

        return {
            "status": "success",
            "message": "Data sent to streaming pipeline",
            "event_id": event_id,
        }

    except Exception as exc:
        db.rollback()

        # Record failed production attempt
        try:
            db.add(
                KafkaEventMetric(
                    event_id=event_id,
                    status="failed",
                    error_message=str(exc)[:1000],
                )
            )
            db.commit()
        except Exception:
            db.rollback()

        raise HTTPException(
            status_code=503,
            detail="Kafka publishing failed. Check backend logs.",
        ) from exc

@app.get("/events/{event_id}")
def get_event_status(event_id: str, db: Session = Depends(get_db)):
    """Get processing status and prediction for one Kafka event."""

    try:
        result = (
            db.query(
                CustomerRecord.event_id,
                Prediction.predicted_class,
                Prediction.churn_probability,
                Prediction.predicted_at,
                ModelVersion.version.label("model_version"),
            )
            .join(
                Prediction,
                CustomerRecord.record_id == Prediction.record_id
            )
            .join(
                ModelVersion,
                Prediction.model_version_id == ModelVersion.model_version_id
            )
            .filter(
                CustomerRecord.event_id == event_id,
                CustomerRecord.source == "kafka"
            )
            .first()
        )

        if result:
            return {
                "status": "completed",
                "event_id": result.event_id,
                "prediction": result.predicted_class,
                "probability": round(
                    float(result.churn_probability) * 100, 2
                ),
                "model_version": result.model_version,
                "predicted_at": result.predicted_at.isoformat(),
            }

        latest_metric = (
            db.query(KafkaEventMetric)
            .filter(KafkaEventMetric.event_id == event_id)
            .order_by(KafkaEventMetric.created_at.desc())
            .first()
        )

        if latest_metric is None:
            raise HTTPException(status_code=404, detail="Event not found.")

        if latest_metric.status == "failed":
            return {
                "status": "failed",
                "event_id": event_id,
                "error": latest_metric.error_message
                    or "Kafka processing failed."
            }

        return {
            "status": "processing",
            "event_id": event_id,
            "message": "Waiting for Kafka consumer processing."
        }

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Could not retrieve event status."
        ) from exc

@app.get("/latest_prediction")
def latest_prediction(db: Session = Depends(get_db)):

    try:
        result = (
            db.query(
                CustomerRecord.event_id,
                CustomerRecord.customer_id,
                Prediction.predicted_class,
                Prediction.churn_probability,
                Prediction.predicted_at,
                ModelVersion.version.label("model_version"),
            )
            .join(
                Prediction,
                CustomerRecord.record_id == Prediction.record_id
            )
            .join(
                ModelVersion,
                Prediction.model_version_id == ModelVersion.model_version_id
            )
            .filter(CustomerRecord.source == "kafka")
            .order_by(Prediction.predicted_at.desc())
            .first()
        )

        if result is None:
            return {
                "status": "empty",
                "message": "No streaming prediction available yet."
            }

        probability = float(result.churn_probability) * 100

        return {
            "status": "success",
            "event_id": result.event_id,
            "customer_id": result.customer_id,
            "prediction": result.predicted_class,
            "probability": round(probability, 2),
            "message": (
                "Customer will churn"
                if result.predicted_class == "Yes"
                else "Customer will stay"
            ),
            "model_version": result.model_version,
            "predicted_at": result.predicted_at.isoformat()
        }

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Could not retrieve latest prediction."
        ) from exc


@app.get("/analytics/realtime")
def realtime_analytics(db: Session = Depends(get_db)):
    """Return aggregate analytics for Kafka prediction events only."""

    try:
        # Base query: Kafka predictions only
        base_query = (
            db.query(
                CustomerRecord.record_id,
                CustomerRecord.customer_id,
                CustomerRecord.event_id,
                Prediction.predicted_class,
                Prediction.churn_probability,
                Prediction.predicted_at,
                ModelVersion.version.label("model_version"),
            )
            .join(
                Prediction,
                CustomerRecord.record_id == Prediction.record_id
            )
            .join(
                ModelVersion,
                Prediction.model_version_id == ModelVersion.model_version_id
            )
            .filter(CustomerRecord.source == "kafka")
        )

        # Overall KPIs
        summary = db.query(
            func.count(Prediction.prediction_id).label("total_predictions"),
            func.sum(
                case(
                    (Prediction.predicted_class == "Yes", 1),
                    else_=0
                )
            ).label("churn_predictions"),
            func.sum(
                case(
                    (Prediction.predicted_class == "No", 1),
                    else_=0
                )
            ).label("non_churn_predictions"),
            func.avg(Prediction.churn_probability).label("avg_probability"),
        ).join(
            CustomerRecord,
            Prediction.record_id == CustomerRecord.record_id
        ).filter(
            CustomerRecord.source == "kafka"
        ).one()

        total = int(summary.total_predictions or 0)
        churn = int(summary.churn_predictions or 0)
        non_churn = int(summary.non_churn_predictions or 0)

        average_probability = (
            float(summary.avg_probability or 0) * 100
        )

        # Risk distribution
        risk_counts = db.query(
            func.sum(
                case(
                    (Prediction.churn_probability < 0.30, 1),
                    else_=0
                )
            ).label("low"),
            func.sum(
                case(
                    (
                        (Prediction.churn_probability >= 0.30)
                        & (Prediction.churn_probability <= 0.60),
                        1
                    ),
                    else_=0
                )
            ).label("medium"),
            func.sum(
                case(
                    (Prediction.churn_probability > 0.60, 1),
                    else_=0
                )
            ).label("high"),
        ).join(
            CustomerRecord,
            Prediction.record_id == CustomerRecord.record_id
        ).filter(
            CustomerRecord.source == "kafka"
        ).one()

        
        hourly_activity = (
        db.query(
            func.date_trunc(
                "hour", Prediction.predicted_at
            ).label("hour"),
            func.count(Prediction.prediction_id).label("total"),
            func.sum(
                case(
                    (Prediction.predicted_class == "Yes", 1),
                    else_=0
                )
            ).label("churn")
        )
        .join(
            CustomerRecord,
            Prediction.record_id == CustomerRecord.record_id
        )
        .filter(
            CustomerRecord.source == "kafka",
            Prediction.predicted_at >= func.now() - text("INTERVAL '24 hours'")
        )
        .group_by(text("1"))
        .order_by(text("1"))
        .all()
    )

        # Latest 20 Kafka events
        recent_rows = (
            base_query
            .order_by(Prediction.predicted_at.desc())
            .limit(20)
            .all()
        )

        recent_events = [
            {
                "event_id": row.event_id,
                "customer_id": row.customer_id,
                "prediction": row.predicted_class,
                "churn_probability": round(
                    float(row.churn_probability) * 100, 2
                ),
                "model_version": row.model_version,
                "predicted_at": row.predicted_at.isoformat(),
            }
            for row in recent_rows
        ]

        return {
            "status": "success",
            "summary": {
                "total_predictions": total,
                "churn_predictions": churn,
                "non_churn_predictions": non_churn,
                "average_churn_probability": round(
                    average_probability, 2
                ),
                "predicted_churn_rate": round(
                    (churn / total) * 100, 2
                ) if total else 0,
            },
            "risk_distribution": {
                "low": int(risk_counts.low or 0),
                "medium": int(risk_counts.medium or 0),
                "high": int(risk_counts.high or 0),
            },
            "hourly_activity": [
                {
                    "hour": row.hour.isoformat() if row.hour else None,
                    "total": int(row.total or 0),
                    "churn": int(row.churn or 0)
                }
                for row in hourly_activity
            ],
            "recent_events": recent_events,
        }

    except Exception as exc:
        print("REALTIME ANALYTICS ERROR:", repr(exc), flush=True)
        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail="Could not retrieve real-time analytics."
        ) from exc

@app.get("/analytics/kafka")
def kafka_analytics(db: Session = Depends(get_db)):
    """Kafka producer and consumer performance metrics."""

    try:
        # Event counts by status
        status_rows = (
            db.query(
                KafkaEventMetric.status,
                func.count(KafkaEventMetric.metric_id).label("total")
            )
            .group_by(KafkaEventMetric.status)
            .all()
        )

        counts = {
            row.status: int(row.total)
            for row in status_rows
        }

        produced = counts.get("produced", 0)
        consumed = counts.get("consumed", 0)
        duplicates = counts.get("duplicate", 0)
        failed = counts.get("failed", 0)

        # Consumer latency
        latency = db.query(
            func.avg(
                KafkaEventMetric.processing_latency_ms
            ).label("average"),
            func.max(
                KafkaEventMetric.processing_latency_ms
            ).label("maximum"),
        ).filter(
            KafkaEventMetric.status == "consumed",
            KafkaEventMetric.processing_latency_ms.isnot(None)
        ).one()

        # Throughput: successful events per minute, last 60 minutes
        throughput_rows = (
            db.query(
                func.date_trunc(
                    "minute", KafkaEventMetric.created_at
                ).label("minute"),
                func.count(KafkaEventMetric.metric_id).label("total")
            )
            .filter(
                KafkaEventMetric.status == "consumed",
                KafkaEventMetric.created_at >= (
                    func.now() - text("INTERVAL '60 minutes'")
                )
            )
            .group_by(text("1"))
            .order_by(text("1"))
            .all()
        )

        # Latest 20 monitoring events
        recent_rows = (
            db.query(KafkaEventMetric)
            .order_by(KafkaEventMetric.created_at.desc())
            .limit(20)
            .all()
        )

        recent_events = [
            {
                "event_id": row.event_id,
                "status": row.status,
                "latency_ms": row.processing_latency_ms,
                "error": row.error_message,
                "created_at": row.created_at.isoformat(),
            }
            for row in recent_rows
        ]

        failure_history = [
            event for event in recent_events
            if event["status"] == "failed"
        ]

        attempts = consumed + failed
        success_rate = (
            consumed / attempts * 100 if attempts else 0
        )

        return {
            "status": "success",
            "summary": {
                "produced": produced,
                "consumed": consumed,
                "duplicates": duplicates,
                "failed": failed,
                "processing_success_rate": round(success_rate, 2),
                "average_latency_ms": round(
                    float(latency.average or 0), 2
                ),
                "maximum_latency_ms": int(latency.maximum or 0),
            },
            "throughput": [
                {
                    "minute": row.minute.isoformat(),
                    "events": int(row.total),
                }
                for row in throughput_rows
            ],
            "recent_events": recent_events,
            "failure_history": failure_history,
        }

    except Exception as exc:
        print("KAFKA ANALYTICS ERROR:", repr(exc), flush=True)

        raise HTTPException(
            status_code=500,
            detail="Could not retrieve Kafka analytics."
        ) from exc


@app.get("/analytics/churn-drivers")
def churn_driver_analytics(db: Session = Depends(get_db)):
    """Analyze churn using one latest labelled record per customer."""

    try:
        # Select the latest labelled record for each customer.
        latest_records = (
            db.query(CustomerRecord.record_id)
            .filter(
                CustomerRecord.actual_churn.isnot(None),
                CustomerRecord.customer_id.isnot(None)
            )
            .distinct(CustomerRecord.customer_id)
            .order_by(
                CustomerRecord.customer_id,
                CustomerRecord.created_at.desc(),
                CustomerRecord.record_id.desc()
            )
            .subquery()
        )

        base_query = (
            db.query(CustomerRecord)
            .join(
                latest_records,
                CustomerRecord.record_id == latest_records.c.record_id
            )
        )

        total_customers = base_query.count()

        if total_customers == 0:
            return {
                "status": "success",
                "summary": {
                    "total_customers": 0,
                    "overall_churn_rate": 0
                },
                "segments": {}
            }

        churned = base_query.filter(
            CustomerRecord.actual_churn.is_(True)
        ).count()

        def get_segments(column):
            rows = (
                base_query.with_entities(
                    column.label("segment"),
                    func.count(CustomerRecord.record_id).label("customers"),
                    func.sum(
                        case(
                            (CustomerRecord.actual_churn.is_(True), 1),
                            else_=0
                        )
                    ).label("churned")
                )
                .group_by(column)
                .order_by(column)
                .all()
            )

            return [
                {
                    "segment": str(row.segment),
                    "customers": int(row.customers),
                    "churned": int(row.churned or 0),
                    "churn_rate": round(
                        int(row.churned or 0)
                        / int(row.customers) * 100,
                        2
                    )
                }
                for row in rows
            ]

        tenure_group = case(
            (CustomerRecord.tenure <= 12, "0-12 months"),
            (CustomerRecord.tenure <= 24, "13-24 months"),
            (CustomerRecord.tenure <= 48, "25-48 months"),
            else_="49-72 months"
        )

        return {
            "status": "success",
            "summary": {
                "total_customers": total_customers,
                "churned_customers": churned,
                "overall_churn_rate": round(
                    churned / total_customers * 100, 2
                )
            },
            "segments": {
                "contract": get_segments(CustomerRecord.contract),
                "tenure_group": get_segments(tenure_group),
                "payment_method": get_segments(
                    CustomerRecord.payment_method
                ),
                "internet_service": get_segments(
                    CustomerRecord.internet_service
                )
            }
        }

    except Exception as exc:
        print("CHURN DRIVER ANALYTICS ERROR:", repr(exc), flush=True)
        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail="Could not retrieve churn driver analytics."
        ) from exc


@app.get("/analytics/churn-statistics")
def churn_statistics(db: Session = Depends(get_db)):
    """Statistical tests on unique customers with actual churn labels."""

    try:
        latest_records = (
            db.query(CustomerRecord)
            .filter(
                CustomerRecord.actual_churn.isnot(None),
                CustomerRecord.customer_id.isnot(None)
            )
            .distinct(CustomerRecord.customer_id)
            .order_by(
                CustomerRecord.customer_id,
                CustomerRecord.created_at.desc(),
                CustomerRecord.record_id.desc()
            )
            .all()
        )

        if not latest_records:
            raise HTTPException(
                status_code=404,
                detail="No labelled customer records found."
            )

        import pandas as pd
        

        df = pd.DataFrame([
            {
                "churn": int(r.actual_churn),
                "contract": r.contract,
                "payment_method": r.payment_method,
                "internet_service": r.internet_service,
                "tenure": r.tenure,
                "monthly_charges": float(r.monthly_charges),
                "total_charges": float(r.total_charges)
            }
            for r in latest_records
        ])

        results = []

        # Categorical variables: Chi-square + Cramer's V
        categorical_features = [
            "contract", "payment_method", "internet_service"
        ]

        for feature in categorical_features:
            table = pd.crosstab(df[feature], df["churn"])
            chi2, p_value, _, _ = chi2_contingency(table)

            n = table.to_numpy().sum()
            min_dim = min(table.shape) - 1
            cramers_v = (
                (chi2 / (n * min_dim)) ** 0.5
                if min_dim > 0 else 0
            )

            results.append({
                "feature": feature,
                "test": "Chi-square",
                "statistic": round(float(chi2), 4),
                "p_value": float(p_value),
                "effect_size": round(float(cramers_v), 4),
                "effect_measure": "Cramer's V"
            })

        # Numerical variables: Mann-Whitney U + rank-biserial effect
        numerical_features = [
            "tenure", "monthly_charges", "total_charges"
        ]

        for feature in numerical_features:
            churned = df.loc[df["churn"] == 1, feature].dropna()
            retained = df.loc[df["churn"] == 0, feature].dropna()

            statistic, p_value = mannwhitneyu(
                churned,
                retained,
                alternative="two-sided"
            )

            n1, n0 = len(churned), len(retained)

            # Positive means higher values tend to occur among churned customers.
            rank_biserial = (
                2 * statistic / (n1 * n0) - 1
                if n1 and n0 else 0
            )

            results.append({
                "feature": feature,
                "test": "Mann-Whitney U",
                "statistic": round(float(statistic), 4),
                "p_value": float(p_value),
                "effect_size": round(float(rank_biserial), 4),
                "effect_measure": "Rank-biserial correlation",
                "churned_median": round(float(churned.median()), 2),
                "retained_median": round(float(retained.median()), 2)
            })

        # Multiple-testing correction
        # Benjamini-Hochberg FDR correction
        p_values = [item["p_value"] for item in results]
        total_tests = len(p_values)

        sorted_indices = sorted(
            range(total_tests),
            key=lambda i: p_values[i]
        )

        adjusted = [1.0] * total_tests
        running_min = 1.0

        for rank_index in range(total_tests - 1, -1, -1):
            original_index = sorted_indices[rank_index]
            rank = rank_index + 1

            corrected_p = (
                p_values[original_index] * total_tests / rank
            )

            running_min = min(running_min, corrected_p)
            adjusted[original_index] = min(running_min, 1.0)
        for item, adjusted_p in zip(results, adjusted):
            item["adjusted_p_value"] = float(adjusted_p)
            item["significant"] = bool(adjusted_p < 0.05)

        results.sort(key=lambda item: item["adjusted_p_value"])

        return {
            "status": "success",
            "sample_size": len(df),
            "tests": results,
            "significance_threshold": 0.05,
            "correction": "Benjamini-Hochberg FDR"
        }

    except HTTPException:
        raise
    except Exception as exc:
        print("CHURN STATISTICS ERROR:", repr(exc), flush=True)
        traceback.print_exc()
        raise HTTPException(
            status_code=500,
            detail="Could not calculate churn statistics."
        ) from exc

    
@app.get("/health/db")
def database_health(db: Session = Depends(get_db)):
    """Verify the API can execute a query against PostgreSQL."""
    try:
        db.execute(text("SELECT 1"))
        return {"status": "ok", "database": "connected"}
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Database unavailable") from exc
