#!/data/data/com.termux/files/usr/bin/bash
set -euo pipefail

echo "=============================================="
echo "  Auto-Reel Beat-Sync Studio — Termux Setup"
echo "=============================================="

echo "[1/5] Updating Termux packages..."
pkg update -y && pkg upgrade -y

echo "[2/5] Installing core packages (Python, FFmpeg, NumPy, SciPy, Termux Tools)..."
pkg install -y python ffmpeg python-numpy python-scipy termux-tools curl

echo "[3/5] Installing Python web & HTTP dependencies..."
pip install --no-cache-dir flask requests werkzeug

echo "[4/5] Creating application directories..."
mkdir -p templates uploads outputs workdir

if [ -f "start.sh" ]; then
  chmod +x start.sh
fi

echo "[5/5] Checking Ollama availability..."
if command -v ollama >/dev/null 2>&1; then
  echo "  [OK] Ollama binary found: $(command -v ollama)"
  if curl -sf http://localhost:11434/api/tags >/dev/null 2>&1; then
    echo "  [OK] Ollama server is running on http://localhost:11434"
  else
    echo "  [INFO] Ollama is installed but not currently running."
    echo "         start.sh will automatically launch 'ollama serve' in the background."
  fi
  echo "  [TIP] Ensure a lightweight model is pulled, e.g.:"
  echo "        ollama pull qwen2.5-coder:3b"
else
  echo "  [WARN] 'ollama' was not found in PATH."
  echo "         The app will still work using the built-in deterministic Beat-Sync planner."
  echo "         To enable AI Director mode in Termux, install Ollama (e.g. via Termux pkg/proot):"
  echo "         pkg install -y ollama && ollama pull qwen2.5-coder:3b"
fi

echo ""
echo "Setup complete! Run './start.sh' to launch Auto-Reel Studio."
