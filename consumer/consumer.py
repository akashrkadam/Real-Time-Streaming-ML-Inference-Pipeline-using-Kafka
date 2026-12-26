"""Consume Kafka customer events, run inference, and persist results in PostgreSQL."""
import json
import os
from dotenv import load_dotenv

load_dotenv()
import pickle
import ssl
import socket
import time
import uuid
from datetime import datetime, timezone
from decimal import Decimal

import pandas as pd
from kafka import KafkaConsumer
from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError

from backend.database.connection import SessionLocal
from backend.database.models import (
    CustomerRecord,
    ModelVersion,
    Prediction,
    KafkaEventMetric,
)

TOPIC_NAME = os.getenv("KAFKA_TOPIC", "customer-churn")
BOOTSTRAP_SERVERS = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "kafka:9092")
KAFKA_USER = os.getenv("KAFKA_USERNAME")
KAFKA_PASS = os.getenv("KAFKA_PASSWORD")
MODEL_VERSION = os.getenv("MODEL_VERSION", "rf-200-v1")
MODEL_NAME = os.getenv("MODEL_NAME", "RandomForestClassifier")
MODEL_PATH = os.getenv("MODEL_PATH", "models/churn_pipeline.pkl")

FEATURE_ORDER = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
    "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
    "MonthlyCharges", "TotalCharges",
]
DB_FIELD_MAP = {
    "SeniorCitizen": "senior_citizen",
    "Partner": "partner",
    "Dependents": "dependents",
    "PhoneService": "phone_service",
    "MultipleLines": "multiple_lines",
    "InternetService": "internet_service",
    "OnlineSecurity": "online_security",
    "OnlineBackup": "online_backup",
    "DeviceProtection": "device_protection",
    "TechSupport": "tech_support",
    "StreamingTV": "streaming_tv",
    "StreamingMovies": "streaming_movies",
    "Contract": "contract",
    "PaperlessBilling": "paperless_billing",
    "PaymentMethod": "payment_method",
    "MonthlyCharges": "monthly_charges",
    "TotalCharges": "total_charges",
}


def load_model():
    with open(MODEL_PATH, "rb") as model_file:
        return pickle.load(model_file)


def build_consumer():
    print("Consumer: preparing Kafka configuration...", flush=True)

    kwargs = {
        "bootstrap_servers": BOOTSTRAP_SERVERS,
        "auto_offset_reset": "earliest",
        "enable_auto_commit": False,
        "group_id": "churn-consumer-group",
        "value_deserializer": lambda raw: json.loads(raw.decode("utf-8")),
        
        "request_timeout_ms": 15000,
        "connections_max_idle_ms": 30000,
    }

    if KAFKA_USER and KAFKA_PASS:
        kwargs.update({
            "security_protocol": "SASL_SSL",
            "sasl_mechanism": "SCRAM-SHA-256",
            "sasl_plain_username": KAFKA_USER,
            "sasl_plain_password": KAFKA_PASS,
            "ssl_context": ssl.create_default_context(
                cafile=os.getenv("KAFKA_CA_PATH", "cert/ca.pem")
            ),
        })

    host, port = BOOTSTRAP_SERVERS.rsplit(":", 1)

    try:
        print(f"Consumer: resolving {host}...", flush=True)

        addresses = socket.getaddrinfo(
            host, int(port), type=socket.SOCK_STREAM
        )

        print(
            "Kafka DNS resolved:",
            [item[4][0] for item in addresses],
            flush=True
        )

        print(f"Consumer: testing TCP port {port}...", flush=True)

        with socket.create_connection(
            (host, int(port)), timeout=8
        ):
            print("Kafka TCP connection successful!", flush=True)

    except Exception as exc:
        print(
            f"Kafka network diagnostic failed: {exc!r}",
            flush=True
        )
        raise

    print("Consumer: creating KafkaConsumer...", flush=True)

    return KafkaConsumer(TOPIC_NAME, **kwargs)
def calculate_latency(payload):
    event_time = payload.get("event_created_at")

    if not event_time:
        return None

    try:
        created_at = datetime.fromisoformat(event_time)
        if created_at.tzinfo is None:
            created_at = created_at.replace(tzinfo=timezone.utc)

        return max(
            0,
            int((datetime.now(timezone.utc) - created_at).total_seconds() * 1000)
        )
    except (ValueError, TypeError):
        return None


def record_failed_event(event_id, exc):
    try:
        with SessionLocal() as db:
            db.add(KafkaEventMetric(
                event_id=event_id,
                status="failed",
                error_message=str(exc)[:1000],
            ))
            db.commit()
    except Exception as metric_error:
        print(f"Could not record failure metric: {metric_error}")

def get_or_create_model_version(db):
    # Keep exactly one active model version for newly persisted predictions.
    db.execute(update(ModelVersion).values(is_active=False))
    version = db.scalar(
        select(ModelVersion).where(ModelVersion.version == MODEL_VERSION)
    )
    if version is None:
        version = ModelVersion(
            version=MODEL_VERSION,
            model_name=MODEL_NAME,
            artifact_path=MODEL_PATH,
            is_active=True,
        )
        db.add(version)
        db.flush()
    elif not version.is_active:
        version.is_active = True
    return version


def predict_and_persist(model, payload):
    event_id = payload.get("event_id") or str(uuid.uuid4())
    event_id = str(event_id)

    # Only the 19 model features are passed to the model. IDs and labels are excluded.
    input_df = pd.DataFrame(
        [{feature: payload[feature] for feature in FEATURE_ORDER}],
        columns=FEATURE_ORDER,
    )
    predicted_class = str(model.predict(input_df)[0])
    classes = [str(value) for value in model.classes_]
    if "Yes" not in classes:
        raise ValueError(f"Model classes do not contain 'Yes': {classes}")
    yes_probability = float(model.predict_proba(input_df)[0][classes.index("Yes")])

    if predicted_class not in {"Yes", "No"}:
        raise ValueError(f"Unexpected prediction class: {predicted_class}")

    customer_values = {
        "customer_id": payload.get("customer_id") or payload.get("customerID"),
        "source": "kafka",
        "event_id": event_id,
        "actual_churn": None,
    }
    for feature in FEATURE_ORDER:
        field_name = DB_FIELD_MAP.get(feature, feature.lower())
        customer_values[field_name] = payload[feature]

   
    latency = calculate_latency(payload)

    # Record and prediction remain atomic.
    with SessionLocal() as db:
        try:
            with db.begin():
                existing = db.scalar(
                    select(CustomerRecord.record_id).where(
                        CustomerRecord.event_id == event_id
                    )
                )

                if existing is not None:
                    db.add(KafkaEventMetric(
                        event_id=event_id,
                        status="duplicate",
                        processing_latency_ms=latency,
                    ))

                    return {
                        "duplicate": True,
                        "event_id": event_id,
                        "prediction": predicted_class,
                        "churn_probability": yes_probability,
                    }

                record = CustomerRecord(**customer_values)
                db.add(record)
                db.flush()

                model_version = get_or_create_model_version(db)

                db.add(Prediction(
                    record_id=record.record_id,
                    model_version_id=model_version.model_version_id,
                    predicted_class=predicted_class,
                    churn_probability=Decimal(str(round(yes_probability, 5))),
                ))

                db.add(KafkaEventMetric(
                    event_id=event_id,
                    status="consumed",
                    processing_latency_ms=latency,
                ))

            return {
                "duplicate": False,
                "event_id": event_id,
                "prediction": predicted_class,
                "churn_probability": yes_probability,
            }

        except IntegrityError:
            db.rollback()

            with db.begin():
                existing = db.scalar(
                    select(CustomerRecord.record_id).where(
                        CustomerRecord.event_id == event_id
                    )
                )

                if existing is not None:
                    db.add(KafkaEventMetric(
                        event_id=event_id,
                        status="duplicate",
                        processing_latency_ms=latency,
                    ))

                    return {
                        "duplicate": True,
                        "event_id": event_id,
                        "prediction": predicted_class,
                        "churn_probability": yes_probability,
                    }

            raise


def main():
    os.makedirs("results", exist_ok=True)
    model = load_model()
    consumer = None

    while consumer is None:
        try:
            print(f"Connecting to Kafka at {BOOTSTRAP_SERVERS}...")
            consumer = build_consumer()
            print("Kafka consumer connected.")

        except Exception as exc:
            print(f"Kafka connection failed: {exc}. Retrying in 10 seconds...")
            time.sleep(10)

    print("Waiting for customer events...")

    try:
        for message in consumer:
            try:
                result = predict_and_persist(model, message.value)

                latest = {
                    "prediction": result["prediction"],
                    "probability": round(
                        result["churn_probability"] * 100, 2
                    ),
                    "message": (
                        "Customer will churn"
                        if result["prediction"] == "Yes"
                        else "Customer will stay"
                    ),
                    "event_id": result["event_id"],
                    "duplicate": result["duplicate"],
                }

                with open(
                    "results/prediction_result.json",
                    "w",
                    encoding="utf-8"
                ) as file:
                    json.dump(latest, file)

                consumer.commit()
                print("Persisted and committed:", latest)

            except Exception as exc:
                event_id = str(
                    message.value.get("event_id", "unknown")
                )
                record_failed_event(event_id, exc)

                print(
                    f"Fatal processing error; "
                    f"leaving message uncommitted: {exc}"
                )
                raise

    finally:
        consumer.close()


if __name__ == "__main__":
    main()
