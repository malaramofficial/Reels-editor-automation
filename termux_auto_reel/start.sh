#!/data/data/com.termux/files/usr/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

OLLAMA_PID=""

cleanup() {
  echo ""
  echo "Shutting down Auto-Reel Studio..."
  if [ -n "$OLLAMA_PID" ] && kill -0 "$OLLAMA_PID" >/dev/null 2>&1; then
    kill "$OLLAMA_PID" >/dev/null 2>&1 || true
  fi
  if command -v termux-wake-unlock >/dev/null 2>&1; then
    termux-wake-unlock || true
  fi
}
trap cleanup EXIT INT TERM

if command -v termux-wake-lock >/dev/null 2>&1; then
  echo "[1/3] Enabling Termux wake lock..."
  termux-wake-lock || true
else
  echo "[1/3] termux-wake-lock not found (skipping)."
fi

echo "[2/3] Checking Ollama service..."
if curl -sf http://localhost:11434/api/tags >/dev/null 2>&1; then
  echo "  [OK] Ollama is already running."
elif command -v ollama >/dev/null 2>&1; then
  echo "  Starting 'ollama serve' in the background..."
  ollama serve > ollama.log 2>&1 &
  OLLAMA_PID=$!
  sleep 2
  if curl -sf http://localhost:11434/api/tags >/dev/null 2>&1; then
    echo "  [OK] Ollama started (PID $OLLAMA_PID)."
  else
    echo "  [INFO] Ollama is still warming up; fallback mode stays ready if needed."
  fi
else
  echo "  [INFO] Ollama not installed; using deterministic Beat-Sync planner."
fi

echo "[3/3] Launching Flask server at http://localhost:5000 ..."
export PYTHONUNBUFFERED=1
python app.py
