#!/bin/bash

cd /app
export PYTHONPATH=/app
export PYTHONUNBUFFERED=1

echo "===== STARTING KAFKA CONSUMER ====="
python -u -m consumer.consumer &
CONSUMER_PID=$!
echo "Consumer process PID: $CONSUMER_PID"

sleep 3

if kill -0 "$CONSUMER_PID" 2>/dev/null; then
    echo "Consumer process is running."
else
    echo "ERROR: Consumer process exited during startup."
fi

echo "===== STARTING FASTAPI ====="
uvicorn backend.main:app --host=127.0.0.1 --port=8000 &

echo "===== STARTING STREAMLIT ====="
exec streamlit run frontend/streamlit_app.py \
    --server.port="${PORT:-8501}" \
    --server.address=0.0.0.0