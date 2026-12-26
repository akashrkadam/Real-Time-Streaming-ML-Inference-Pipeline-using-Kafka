"""Batch CSV inference and atomic persistence to PostgreSQL."""
from __future__ import annotations

import io
import os
import pickle
import uuid
from decimal import Decimal
from functools import lru_cache

import pandas as pd
from sqlalchemy import insert, select, update
from sqlalchemy.orm import Session

from backend.database.models import (
    CustomerRecord,
    ModelVersion,
    Prediction,
    PredictionBatch,
)

MODEL_PATH = os.getenv("MODEL_PATH", "models/churn_pipeline.pkl")
MODEL_VERSION = os.getenv("MODEL_VERSION", "rf-200-v1")
MODEL_NAME = os.getenv("MODEL_NAME", "RandomForestClassifier")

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

# This is the median used by src/train.py for the supplied Telco dataset.
# Do not calculate an imputation value from each uploaded batch.
TRAINING_TOTAL_CHARGES_MEDIAN = 1397.475
MAX_UPLOAD_BYTES = 20 * 1024 * 1024


@lru_cache(maxsize=1)
def load_model():
    with open(MODEL_PATH, "rb") as model_file:
        return pickle.load(model_file)


def _prepare_dataframe(
    raw: pd.DataFrame,
    row_offset: int = 0
) -> tuple[pd.DataFrame, list[str | None], list[bool | None], bool]:
    if raw.empty:
        raise ValueError("The uploaded CSV contains no data rows.")

    missing = [column for column in FEATURE_ORDER if column not in raw.columns]
    if missing:
        raise ValueError(f"Missing required model columns: {missing}")

    customer_ids = (
        raw["customerID"].where(raw["customerID"].notna(), None).astype(object).tolist()
        if "customerID" in raw.columns
        else [None] * len(raw)
    )

    has_actual_labels = "Churn" in raw.columns

    if has_actual_labels:
        labels = raw["Churn"].astype("string").str.strip()
        invalid = labels.notna() & ~labels.isin(["Yes", "No", ""])
        if invalid.any():
            examples = labels[invalid].drop_duplicates().head(5).tolist()
            raise ValueError(
                f"Churn must contain only Yes/No or blank values. Found: {examples}"
            )

        actual_churn = [
            None if pd.isna(x) or x == "" else (x == "Yes")
            for x in labels.tolist()
        ]
    else:
        actual_churn = [None] * len(raw)

    features = raw[FEATURE_ORDER].copy()

    features["TotalCharges"] = pd.to_numeric(
        features["TotalCharges"], errors="coerce"
    ).fillna(TRAINING_TOTAL_CHARGES_MEDIAN)

    features["MonthlyCharges"] = pd.to_numeric(
        features["MonthlyCharges"], errors="coerce"
    )
    features["tenure"] = pd.to_numeric(
        features["tenure"], errors="coerce"
    )
    features["SeniorCitizen"] = pd.to_numeric(
        features["SeniorCitizen"], errors="coerce"
    )

    numeric_columns = [
        "SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"
    ]

    if features[numeric_columns].isna().any().any():
        bad_rows = (
            features[numeric_columns].isna().any(axis=1)
            .to_numpy().nonzero()[0] + row_offset + 2
        )
        raise ValueError(
            f"Invalid or missing numeric values near chunk row(s): {bad_rows.tolist()}"
        )

    for column in ["SeniorCitizen", "tenure"]:
        if ((features[column] % 1) != 0).any():
            raise ValueError(f"{column} must contain whole numbers.")
        features[column] = features[column].astype(int)

    categorical_columns = [
        column for column in FEATURE_ORDER
        if column not in numeric_columns
    ]

    if features[categorical_columns].isna().any().any():
        missing_cells = features[categorical_columns].isna().sum()
        details = {
            key: int(value)
            for key, value in missing_cells.items() if value
        }
        raise ValueError(f"Missing categorical values: {details}")

    for column in categorical_columns:
        features[column] = features[column].astype(str).str.strip()

    if not features["SeniorCitizen"].isin([0, 1]).all():
        raise ValueError("SeniorCitizen must be 0 or 1.")

    if (features["tenure"] < 0).any() or (features["tenure"] > 72).any():
        raise ValueError("tenure must be between 0 and 72 months.")

    if (features[["MonthlyCharges", "TotalCharges"]] < 0).any().any():
        raise ValueError("MonthlyCharges and TotalCharges cannot be negative.")

    return features[FEATURE_ORDER], customer_ids, actual_churn, has_actual_labels

def _get_active_model_version(db: Session) -> ModelVersion:
    db.execute(update(ModelVersion).values(is_active=False))
    version = db.scalar(select(ModelVersion).where(ModelVersion.version == MODEL_VERSION))
    if version is None:
        version = ModelVersion(
            version=MODEL_VERSION,
            model_name=MODEL_NAME,
            artifact_path=MODEL_PATH,
            is_active=True,
        )
        db.add(version)
        db.flush()
    else:
        version.is_active = True
    return version


def run_batch_prediction(db: Session, filename: str, csv_file) -> dict:
    """Process uploaded CSV incrementally and persist predictions."""

    chunk_size = 250

    # Validate the CSV header without loading its data.
    try:
        csv_file.seek(0)
        header = pd.read_csv(
            csv_file,
            encoding="utf-8-sig",
            nrows=0
        )
    except Exception as exc:
        raise ValueError(f"Could not read CSV: {exc}") from exc

    if len(header.columns) == 0:
        raise ValueError("The uploaded CSV has no columns.")

    missing = [
        column for column in FEATURE_ORDER
        if column not in header.columns
    ]

    if missing:
        raise ValueError(f"Missing required model columns: {missing}")

    has_actual_labels = "Churn" in header.columns

    csv_file.seek(0)

    model = load_model()

    classes = [str(value) for value in model.classes_]

    if "Yes" not in classes:
        raise ValueError(
            f"Loaded model does not contain a Yes class: {classes}"
        )

    yes_index = classes.index("Yes")

    batch_uuid = uuid.uuid4()

    batch = PredictionBatch(
        batch_id=batch_uuid,
        filename=filename[:255],
        total_records=0,
        processed_records=0,
        failed_records=0,
        status="processing",
    )

    db.add(batch)
    db.flush()

    model_version = _get_active_model_version(db)
    model_version_id = model_version.model_version_id

    yes_count = 0
    processed_count = 0

    try:
        chunks = pd.read_csv(
            csv_file,
            encoding="utf-8-sig",
            chunksize=chunk_size
        )

        for raw_chunk in chunks:
            features, customer_ids, actual_churn, _ = (
                _prepare_dataframe(raw_chunk, processed_count)
            )

            predicted_classes = model.predict(features)
            probabilities = model.predict_proba(features)[:, yes_index]

            customer_rows = []
            prediction_rows = []

            for offset, values in enumerate(
                features.itertuples(index=False, name=None)
            ):
                row_index = processed_count + offset
                row_number = row_index + 2

                record_id = uuid.uuid4()

                record = {
                    "record_id": record_id,
                    "customer_id": customer_ids[offset],
                    "batch_id": batch_uuid,
                    "source": "batch",
                    "event_id": f"batch-{batch_uuid}-{row_index + 1}",
                    "row_number": row_number,
                    "actual_churn": actual_churn[offset],
                }

                for feature, value in zip(FEATURE_ORDER, values):
                    db_column = DB_FIELD_MAP.get(
                        feature, feature.lower()
                    )

                    if feature in ("MonthlyCharges", "TotalCharges"):
                        value = Decimal(
                            str(round(float(value), 2))
                        )

                    record[db_column] = value

                customer_rows.append(record)

                prediction_rows.append({
                    "prediction_id": uuid.uuid4(),
                    "record_id": record_id,
                    "model_version_id": model_version_id,
                    "predicted_class": str(predicted_classes[offset]),
                    "churn_probability": Decimal(
                        str(round(float(probabilities[offset]), 5))
                    ),
                })

            db.execute(insert(CustomerRecord), customer_rows)
            db.execute(insert(Prediction), prediction_rows)

            yes_count += sum(
                str(value) == "Yes" for value in predicted_classes
            )

            processed_count += len(customer_rows)

            del raw_chunk, features, customer_ids, actual_churn
            del predicted_classes, probabilities
            del customer_rows, prediction_rows

    except Exception:
        raise

    if processed_count == 0:
        raise ValueError("The uploaded CSV contains no data rows.")

    batch.total_records = processed_count
    batch.processed_records = processed_count
    batch.status = "completed"

    db.flush()

    return {
        "status": "success",
        "batch_id": str(batch_uuid),
        "filename": filename,
        "total_records": processed_count,
        "processed_records": processed_count,
        "failed_records": 0,
        "predicted_churn": yes_count,
        "predicted_non_churn": processed_count - yes_count,
        "actual_labels_included": has_actual_labels,
    }