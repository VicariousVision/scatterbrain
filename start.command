#!/bin/zsh
# Start Ollama, the FastAPI backend and the Streamlit frontend.
# Double-click in Finder, or run ./start.command. Press Ctrl+C to stop all.
cd "$(dirname "$0")"
ROOT="$PWD"
LOGS="$ROOT/logs"
mkdir -p "$LOGS"

pids=()
cleanup() {
  echo "\nStopping..."
  for p in $pids; do kill "$p" 2>/dev/null; done
  exit 0
}
trap cleanup INT TERM

if ! curl -s -m 2 http://127.0.0.1:11434/api/tags >/dev/null; then
  echo "Starting Ollama..."
  ollama serve > "$LOGS/ollama.log" 2>&1 &
  pids+=$!
  for i in {1..20}; do
    curl -s -m 1 http://127.0.0.1:11434/api/tags >/dev/null && break
    sleep 1
  done
fi
echo "Ollama:   http://127.0.0.1:11434"

echo "Starting backend..."
(cd "$ROOT/backend" && exec .venv/bin/uvicorn main:app --host 127.0.0.1 --port 8000) \
  > "$LOGS/backend.log" 2>&1 &
pids+=$!
for i in {1..60}; do
  curl -s -m 1 http://127.0.0.1:8000/health >/dev/null && break
  sleep 1
done
echo "Backend:  http://127.0.0.1:8000/docs"

echo "Starting frontend..."
(cd "$ROOT/frontend" && exec .venv/bin/streamlit run app.py \
  --server.address 127.0.0.1 --server.port 8501 --server.headless true) \
  > "$LOGS/frontend.log" 2>&1 &
pids+=$!
sleep 3
echo "Frontend: http://127.0.0.1:8501"
open http://127.0.0.1:8501

echo "\nLogs in $LOGS. Press Ctrl+C to stop.\n"
tail -f "$LOGS/backend.log" "$LOGS/frontend.log" &
pids+=$!
wait
