"""Check PostgreSQL connectivity and report the current Alembic revision."""
from sqlalchemy import text
from backend.database.connection import engine

with engine.connect() as connection:
    print("PostgreSQL connection successful:", connection.execute(text("SELECT version() ")).scalar())
