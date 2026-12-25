# PostgreSQL setup (Phase 2)

## What was added

- PostgreSQL 16 service with a persistent Docker volume and readiness check.
- SQLAlchemy 2.x + psycopg 3 connection/session setup.
- Initial schema for prediction batches, immutable customer input snapshots, predictions, and model versions.
- Alembic migration `0001_initial`.
- `/health/db` endpoint for checking API-to-PostgreSQL connectivity.
- Compose now builds backend, frontend, and consumer from the existing root Dockerfile (the old Compose file referenced three Dockerfiles that were not in the project).
- Streamlit uses `API_BASE_URL`, so it can reach the backend service from its own container.

## Start locally

1. Copy `.env.example` to `.env` and change `POSTGRES_PASSWORD`.
2. Start the stack:

   ```bash
   docker compose up --build -d
   ```

3. Apply the initial database migration:

   ```bash
   docker compose exec backend alembic upgrade head
   ```

4. Verify database connectivity:

   Open `http://localhost:8000/health/db` or run:

   ```bash
   docker compose exec backend python scripts/check_db.py
   ```

5. Open Streamlit at `http://localhost:8501`.

## Useful commands

```bash
docker compose ps
docker compose logs -f db backend kafka consumer
docker compose down
```

`docker compose down` preserves the PostgreSQL volume. To delete the database contents as well, use `docker compose down -v` (destructive).

## Notes

- The default password is for local development only. Do not use it in a public deployment.
- The existing prediction routes and consumer are not yet writing to PostgreSQL. That integration is the next implementation step after confirming this database setup works.
- The database stores `actual_churn` separately from the 19 model features. It must never be passed into inference.
- Each incoming event will get a unique `event_id` for safe retry handling when Kafka persistence is implemented.


## Kafka prediction persistence (next integration increment)

The Kafka consumer now:
- Requires an `event_id` from the API and uses the database unique constraint to avoid duplicate event persistence.
- Runs inference using only the 19 model features.
- extracts the probability for the `Yes` class specifically.
- writes a customer input snapshot and prediction in one SQLAlchemy transaction.
- records the model version in `model_versions`.
- disables Kafka auto-commit and commits the offset only after the database transaction succeeds.
- retains `results/prediction_result.json` temporarily for compatibility with the existing frontend.

Set `MODEL_VERSION` and `MODEL_NAME` in `.env` when changing model artifacts. The model version is an application-supplied identifier; update it whenever the deployed artifact changes.
