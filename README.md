# Customer Intelligence & Churn Analytics Platform

**End-to-End Customer Churn Prediction, Analytics & Real-Time ML Inference**

[![Live Application](https://img.shields.io/badge/Live%20Application-Visit%20App-2ea44f?style=for-the-badge)](https://customer-churn-prediction-fullstack-mlops.onrender.com)
[![GitHub](https://img.shields.io/badge/GitHub-Repository-181717?style=for-the-badge&logo=github)](https://github.com/akashrkadam/Real-Time-Streaming-ML-Inference-Pipeline-using-Kafka)

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Machine%20Learning-orange?logo=scikitlearn)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi)
![Streamlit](https://img.shields.io/badge/Streamlit-Frontend-FF4B4B?logo=streamlit)
![Apache Kafka](https://img.shields.io/badge/Apache%20Kafka-Streaming-231F20?logo=apachekafka)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-Database-4169E1?logo=postgresql)
![Docker](https://img.shields.io/badge/Docker-Containerization-2496ED?logo=docker)

---
## Navigation

- [Overview](#overview)
- [Key Features](#key-features)
- [Machine Learning Performance](#machine-learning-performance)
- [System Architecture](#system-architecture)
- [Application Workflows](#application-workflows)
- [Technology Stack](#technology-stack)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Accessing the Application](#accessing-the-application)
- [Future Improvements](#future-improvements)

---

## Overview

Customer Intelligence & Churn Analytics Platform is an end-to-end Data Science and Machine Learning application designed to predict customer churn and provide insights into customer behavior.

The platform combines a Random Forest classification pipeline with real-time event streaming, batch CSV prediction, REST APIs, and persistent PostgreSQL storage.

Using the Telco Customer Churn dataset containing **7,043 customer records**, the project develops a predictive model and integrates it into an application for customer-level predictions and churn analytics.

### Project Objectives

- Develop and evaluate a customer churn classification model.
- Identify customers with a higher likelihood of churn.
- Support individual and batch prediction workflows.
- Process prediction events using Apache Kafka.
- Persist customer and prediction records in PostgreSQL.
- Present customer churn insights through an interactive dashboard.

## Key Features

<details>
<summary><strong>1. Machine Learning & Predictive Analytics</strong></summary>

- Random Forest classification model.
- Data preprocessing and feature transformation.
- Missing-value imputation using training data.
- Categorical encoding using OneHotEncoder.
- Numerical feature scaling using StandardScaler.
- Evaluation using accuracy, ROC-AUC, classification report, and churn recall.

</details>

<details>
<summary><strong>2. Real-Time ML Inference</strong></summary>

- FastAPI-based prediction backend.
- Kafka-based event streaming.
- Independent Kafka consumer.
- Model inference through the consumer workflow.
- PostgreSQL persistence of prediction results.

</details>

<details>
<summary><strong>3. Batch CSV Prediction</strong></summary>

- Upload customer records through CSV files.
- Process records in chunks.
- Generate predictions for multiple customers.
- Paginated prediction results.
- Download prediction outputs as CSV.

</details>

<details>
<summary><strong>4. Customer Churn Analytics</strong></summary>

- Customer churn distribution.
- Analysis of customer characteristics.
- Churn driver visualizations.
- Interactive dashboard for exploring customer information.

</details>

<details>
<summary><strong>5. Database & Deployment</strong></summary>

- PostgreSQL for persistent storage.
- SQLAlchemy database integration.
- Alembic database migrations.
- Docker Compose multi-service environment.
- Render deployment of the web application.

</details>

---

## Machine Learning Performance

### Dataset Overview

| Property            | Details                  |
| ------------------- | ------------------------ |
| Dataset             | Telco Customer Churn     |
| Total records       | 7,043                    |
| Target variable     | Churn                    |
| Problem type        | Binary Classification    |
| Training-test split | 80:20                    |
| Random state        | 42                       |
| Algorithm           | Random Forest Classifier |

### Model Configuration

| Parameter                |          Value |
| ------------------------ | -------------: |
| Number of estimators     |            200 |
| Maximum tree depth       |             10 |
| Missing-value imputation |         Median |
| Categorical encoding     |  OneHotEncoder |
| Numerical scaling        | StandardScaler |

### Evaluation Results

| Metric       |      Score |
| ------------ | ---------: |
| Accuracy     | **80.20%** |
| ROC-AUC      | **0.8364** |
| Churn Recall | **52.41%** |

### Classification Report

| Class            | Precision | Recall | F1-score | Support |
| ---------------- | --------: | -----: | -------: | ------: |
| No Churn         |      0.84 |   0.90 |     0.87 |   1,035 |
| Churn            |      0.66 |   0.52 |     0.58 |     374 |
| Macro Average    |      0.75 |   0.71 |     0.73 |   1,409 |
| Weighted Average |      0.79 |   0.80 |     0.79 |   1,409 |

### Evaluation Approach

The model was evaluated using a stratified 80:20 train-test split
with random state 42.

- Training records: 5,634
- Testing records: 1,409
- Positive class: Yes (Churn)

**Key observations:**

- ROC-AUC of 0.8364 indicates good class discrimination.
- Churn recall of 52.41% means the model identifies approximately
  52 out of every 100 actual churn customers at the selected
  classification threshold.
- The difference between churn precision and recall suggests
  opportunities for threshold optimization.

These results are from the held-out test dataset, not live
production monitoring.

---
## System Architecture

The application uses a containerized architecture. FastAPI handles REST requests and publishes real-time prediction events to Kafka. An independent Kafka consumer performs model inference and stores prediction results in PostgreSQL.

### Architecture Overview

```mermaid
flowchart TD
    A[Customer Data] --> B[Streamlit Application]

    B --> C{Prediction Mode}

    C -->|Real-Time| D[FastAPI Backend]
    C -->|Batch CSV| E[Batch Processing]

    D -->|Publish Event| F[Apache Kafka]
    F --> G[Kafka Consumer]

    G --> H[Random Forest Inference]
    E --> H

    H --> I[PostgreSQL Database]
    I --> J[Prediction Results]

    B --> K[Customer Analytics Dashboard]
```

### Docker Compose Services

| Service | Responsibility |
|---|---|
| Frontend | Streamlit user interface |
| Backend | FastAPI REST API and Kafka producer |
| Consumer | Kafka event consumption and ML inference |
| Kafka | Event streaming |
| Zookeeper | Kafka coordination |
| Database | PostgreSQL persistence |

---

## Application Workflows

### 1. Real-Time Prediction Workflow

```mermaid
sequenceDiagram
    participant U as User
    participant UI as Streamlit
    participant API as FastAPI
    participant K as Kafka
    participant C as Kafka Consumer
    participant DB as PostgreSQL

    U->>UI: Submit customer details
    UI->>API: POST /predict
    API->>K: Publish prediction event
    API-->>UI: Return event ID
    K->>C: Deliver event
    C->>C: Run ML inference
    C->>DB: Persist prediction result

    loop Poll until completed or failed
        UI->>API: GET /events/{event_id}
        API-->>UI: Return event status and result
    end

    UI-->>U: Display prediction
```

### 2. Batch Prediction Workflow

1. Upload a customer CSV file.
2. Validate the uploaded dataset.
3. Process records in chunks.
4. Apply the trained preprocessing and prediction pipeline.
5. Generate churn predictions.
6. Inspect historical batch results with pagination (100 records per page).
7. Export batch prediction results as CSV.

### 3. Customer Analytics Workflow

1. Retrieve customer and prediction information.
2. Explore churn distribution.
3. Analyze customer characteristics and churn-associated factors.
4. View insights through interactive dashboard visualizations.

---

## Technology Stack

| Category          | Technologies                |
| ----------------- | --------------------------- |
| Programming       | Python                      |
| Data Manipulation | Pandas, NumPy               |
| Machine Learning  | Scikit-learn, Random Forest |
| Backend           | FastAPI                     |
| Frontend          | Streamlit                   |
| Event Streaming   | Apache Kafka                |
| Database          | PostgreSQL                  |
| ORM & Migrations  | SQLAlchemy, Alembic         |
| Containerization  | Docker, Docker Compose      |
| Deployment        | Render                      |
| Version Control   | Git, GitHub                 |

---

## Project Structure

```text
project/
│
├── backend/
│   ├── database/
│   │   ├── __init__.py
│   │   ├── connection.py
│   │   └── models.py
│   ├── services/
│   │   ├── __init__.py
│   │   └── batch_prediction.py
│   ├── __init__.py
│   └── main.py
│
├── consumer/
│   └── consumer.py
│
├── frontend/
│   ├── sample_customer_churn.csv
│   └── streamlit_app.py
│
├── models/
│   └── churn_pipeline.pkl
│
├── migrations/
│   ├── versions/
│   │   ├── 0001_initial_schema.py
│   │   └── 0002_kafka_event_metrics.py
│   ├── env.py
│   └── script.py.mako
│
├── scripts/
│   └── check_db.py
│
├── src/
│   └── train.py
│
├── cert/
│   └── ca.pem
│
├── .dockerignore
├── .env.example
├── .gitattributes
├── .gitignore
├── alembic.ini
├── docker-compose.yml
├── Dockerfile
├── requirements.txt
├── start.sh
├── README.md
└── README_DATABASE.md
---

## Getting Started

### Prerequisites

Make sure you have the following installed:

- Git
- Docker Desktop
- Docker Compose

### 1. Clone the Repository

```bash
git clone https://github.com/akashrkadam/Real-Time-Streaming-ML-Inference-Pipeline-using-Kafka.git

cd Real-Time-Streaming-ML-Inference-Pipeline-using-Kafka
```

### 2. Configure Environment Variables

Create a local `.env` file from the example:

```bash
cp .env.example .env
```

The example configuration includes:

```env
POSTGRES_DB=churn_db
POSTGRES_USER=churn_user
POSTGRES_PASSWORD=change_me_locally

KAFKA_USERNAME=
KAFKA_PASSWORD=

MODEL_VERSION=rf-200-v1
MODEL_NAME=RandomForestClassifier
```

For local Docker Kafka, the optional Kafka cloud credentials can remain blank.

Replace the example database password with a secure local value when needed.

**Important:** Never commit your actual `.env` file or credentials to GitHub.

### 3. Build and Start the Services

```bash
docker compose up --build -d
```

This starts the application services defined in Docker Compose.

### 4. Verify Running Containers

```bash
docker compose ps
```

### 5. View Service Logs

```bash
docker compose logs -f
```

---

## Accessing the Application

Once the services are running, access the local application through these endpoints:

| Service                       | URL                                                      |
| ----------------------------- | -------------------------------------------------------- |
| Streamlit Application         | [http://localhost:8501](http://localhost:8501)           |
| FastAPI Backend               | [http://localhost:8000](http://localhost:8000)           |
| FastAPI Swagger Documentation | [http://localhost:8000/docs](http://localhost:8000/docs) |
| PostgreSQL                    | `localhost:5433`                                         |
| Kafka                         | `localhost:9092`                                         |

### Stop the Application

```bash
docker compose down
```

To remove containers and the associated local PostgreSQL volume:

```bash
docker compose down -v
```

> **Warning:** The `-v` option deletes the associated local database volume and its stored data.

---

## Project Documentation & Links

| Resource               | Link                                                                                                     |
| ---------------------- | -------------------------------------------------------------------------------------------------------- |
| Live Application       | [Open Application](https://customer-churn-prediction-fullstack-mlops.onrender.com)                       |
| GitHub Repository      | [View Source Code](https://github.com/akashrkadam/Real-Time-Streaming-ML-Inference-Pipeline-using-Kafka) |
| API Documentation      | [Open Local Swagger Docs](http://localhost:8000/docs)                                                    |
| Database Documentation | `README_DATABASE.md`                                                                                     |

---

## Future Improvements

- Explainable AI using SHAP.
- Advanced customer segmentation.
- Model monitoring and data drift detection.
- Automated model retraining.
- Improved churn recall through threshold optimization and class-imbalance analysis.
- Enhanced business intelligence and customer retention insights.

---

**Built with Python, Machine Learning, Kafka & Data Analytics.**

*Customer Intelligence & Churn Analytics Platform*
