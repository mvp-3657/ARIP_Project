#!/bin/bash
# ─────────────────────────────────────────────────────────────────
# ARIP — Autonomous Research Intelligence Platform
# Start both backend and frontend with a single command
# Usage:  chmod +x start.sh && ./start.sh
# ─────────────────────────────────────────────────────────────────

set -e

ROOT="$(cd "$(dirname "$0")" && pwd)"
BACKEND="$ROOT/backend"
FRONTEND="$ROOT/frontend"

echo ""
echo "  ╔══════════════════════════════════════════════╗"
echo "  ║   ARIP — Research Intelligence Platform      ║"
echo "  ╚══════════════════════════════════════════════╝"
echo ""

# ── Kill anything already on 8000 / 3000 ─────────────────────────
echo "→ Freeing ports..."
lsof -ti:8000 | xargs kill -9 2>/dev/null || true
lsof -ti:3000 | xargs kill -9 2>/dev/null || true
sleep 1

# ── Backend ───────────────────────────────────────────────────────
echo "→ Starting FastAPI backend on :8000 ..."
cd "$BACKEND"

# Create uploads dir if missing
mkdir -p uploads ml/models

# Start uvicorn in background, log to /tmp/arip_backend.log
uvicorn app.main:app --host 0.0.0.0 --port 8000 \
  > /tmp/arip_backend.log 2>&1 &
BACKEND_PID=$!
echo "  Backend PID: $BACKEND_PID"

# Wait for backend ready
for i in $(seq 1 15); do
  sleep 1
  if curl -sf http://localhost:8000/health > /dev/null 2>&1; then
    echo "  ✅ Backend ready → http://localhost:8000"
    echo "  📖 API docs     → http://localhost:8000/docs"
    break
  fi
  if [ $i -eq 15 ]; then
    echo "  ⚠️  Backend slow to start — check /tmp/arip_backend.log"
  fi
done

# ── Frontend ──────────────────────────────────────────────────────
echo ""
echo "→ Starting Next.js frontend on :3000 ..."
cd "$FRONTEND"
npm run dev > /tmp/arip_frontend.log 2>&1 &
FRONTEND_PID=$!
echo "  Frontend PID: $FRONTEND_PID"

# Wait for frontend ready
for i in $(seq 1 20); do
  sleep 1
  if curl -sf http://localhost:3000 > /dev/null 2>&1; then
    echo "  ✅ Frontend ready → http://localhost:3000"
    break
  fi
  if [ $i -eq 20 ]; then
    echo "  ⚠️  Frontend slow to start — check /tmp/arip_frontend.log"
  fi
done

echo ""
echo "  ╔══════════════════════════════════════════════╗"
echo "  ║  🚀 ARIP is running!                         ║"
echo "  ║                                              ║"
echo "  ║  App:      http://localhost:3000             ║"
echo "  ║  API docs: http://localhost:8000/docs        ║"
echo "  ╚══════════════════════════════════════════════╝"
echo ""
echo "  How to use:"
echo "  1. Open http://localhost:3000"
echo "  2. Drag & drop your research PDFs"
echo "  3. Wait for analysis (2–5s per paper)"
echo "  4. Click 'Detect Gaps' to find research opportunities"
echo ""
echo "  Logs:  /tmp/arip_backend.log  |  /tmp/arip_frontend.log"
echo "  Stop:  kill $BACKEND_PID $FRONTEND_PID  (or Ctrl+C)"
echo ""

# Keep script alive, kill children on Ctrl+C
trap "echo ''; echo 'Stopping ARIP...'; kill $BACKEND_PID $FRONTEND_PID 2>/dev/null; exit 0" INT TERM
wait
