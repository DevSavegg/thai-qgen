#!/usr/bin/env bash
# Boots the inference pod: pinned Ollama on 127.0.0.1, the locked models, warm-up, then the
# authenticating gateway on the exposed port. launch_inference.py's bootstrap command downloads this
# file, gateway.py, provision.py and models.lock.json from the private model repo into one folder
# and runs it from there. Runbook: docs/deploy-runpod.md.
#
# Environment (set on the pod by launch_inference.py):
#   QGEN_GATEWAY_TOKEN   bearer token clients must send (required)
#   HF_TOKEN             read token for the private repo (required for private models)
#   QGEN_HF_MODEL_REPO   the private repo id (required for private models)
#   QGEN_HF_REVISION     branch, tag or commit of that repo (default main)
#   QGEN_GATEWAY_PORT    port the gateway listens on (default 8080)
#   QGEN_MAX_HOURS       stop the pod after this many hours; 0 or empty disables (default 0)
#   QGEN_MODELS          models to provision: names or aliases, comma-separated, or "all"
#                        (default: the required models in models.lock.json)
#   OLLAMA_VERSION       Ollama release to install (default: the version the lock was made with)
#   OLLAMA_MODELS        Ollama's store (default /workspace/ollama, kept across stop and start)
#   QGEN_MODELS_DIR      download folder for private files (default /workspace/models)
#   QGEN_ALLOW_DIGEST_MISMATCH=1  open the gateway even when a digest differs from the lock
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOCK="$HERE/models.lock.json"
PORT="${QGEN_GATEWAY_PORT:-8080}"
WORKSPACE="/workspace"
[ -d "$WORKSPACE" ] || WORKSPACE="$HOME"
export OLLAMA_MODELS="${OLLAMA_MODELS:-$WORKSPACE/ollama}"
export QGEN_MODELS_DIR="${QGEN_MODELS_DIR:-$WORKSPACE/models}"
export HF_HOME="${HF_HOME:-$WORKSPACE/hf-cache}"
LOG_DIR="$WORKSPACE/qgen-logs"
VENV="$WORKSPACE/qgen-venv"
HF_HUB_VERSION="2.4.0"   # same huggingface-hub as the repository's uv.lock
mkdir -p "$OLLAMA_MODELS" "$QGEN_MODELS_DIR" "$LOG_DIR"

log() { echo "[start $(date -u +%H:%M:%S)] $*"; }

# A failed boot keeps the container alive without the gateway (clients see the pod as
# unreachable and use their fallback) instead of exiting: an exiting container is restarted, which
# would repeat the failure.
fail() {
  log "boot failed: $*"
  log "the gateway stays closed; logs are in $LOG_DIR"
  sleep infinity
}

# 1. Self-stop timer first, so a pod whose boot fails still stops on time.
schedule_stop() {
  local hours="${QGEN_MAX_HOURS:-0}" seconds
  seconds="$(python3 -c "import sys; h = float(sys.argv[1] or 0); print(max(int(h * 3600), 0))" \
    "$hours")"
  if [ "$seconds" -le 0 ]; then
    log "no QGEN_MAX_HOURS: the pod runs until it is stopped"
    return
  fi
  if [ -z "${RUNPOD_POD_ID:-}" ] \
     || { ! command -v runpodctl >/dev/null 2>&1 && [ -z "${RUNPOD_API_KEY:-}" ]; }; then
    log "warning: cannot schedule the stop (no RUNPOD_POD_ID, runpodctl or pod API key);" \
      "stop the pod by hand"
    return
  fi
  # The deadline survives a container restart within one run (it is kept on /workspace), and a
  # deadline in the past (the pod was stopped and started again) is replaced by a new one.
  local now deadline file="$WORKSPACE/qgen-stop-at"
  now="$(date +%s)"
  deadline="$(cat "$file" 2>/dev/null || echo 0)"
  if [ "$deadline" -le "$now" ] || [ "$deadline" -gt $((now + seconds)) ]; then
    deadline=$((now + seconds))
    echo "$deadline" >"$file"
  fi
  log "the pod stops itself at $(date -u -d "@$deadline" +%H:%M) UTC (QGEN_MAX_HOURS=${hours})"
  (
    sleep $((deadline - now))
    echo "[start] QGEN_MAX_HOURS reached: stopping pod $RUNPOD_POD_ID"
    runpodctl pod stop "$RUNPOD_POD_ID" || runpodctl stop pod "$RUNPOD_POD_ID" \
      || curl -fsS -X POST "https://api.runpod.io/v2/pods/$RUNPOD_POD_ID/action" \
           -H "Authorization: Bearer ${RUNPOD_API_KEY:-}" -H "Content-Type: application/json" \
           -d '{"action":"stop"}' >/dev/null
  ) >>"$LOG_DIR/self-stop.log" 2>&1 &
}
schedule_stop

TOKEN="${QGEN_GATEWAY_TOKEN:-}"
if [ "${#TOKEN}" -lt 24 ]; then
  fail "QGEN_GATEWAY_TOKEN is missing or shorter than 24 characters; refusing to expose Ollama"
fi

# 2. Pinned Ollama.
LOCK_VERSION="$(python3 -c \
  "import json, sys; print(json.load(open(sys.argv[1]))['ollama_version'])" "$LOCK")" \
  || fail "cannot read $LOCK"
OLLAMA_VERSION="${OLLAMA_VERSION:-$LOCK_VERSION}"
installed="$(ollama --version 2>/dev/null | grep -oE '[0-9]+\.[0-9]+\.[0-9]+' | head -n1 || true)"
if [ "$installed" != "$OLLAMA_VERSION" ]; then
  log "installing Ollama $OLLAMA_VERSION"
  if ! command -v zstd >/dev/null 2>&1; then
    { DEBIAN_FRONTEND=noninteractive apt-get update -qq \
      && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq zstd >/dev/null; } \
      || fail "installing zstd (needed by the Ollama installer) failed"
  fi
  curl -fsSL https://ollama.com/install.sh | OLLAMA_VERSION="$OLLAMA_VERSION" sh \
    || fail "Ollama install failed"
fi

# 3. Ollama on loopback only: the gateway is the only way in.
log "starting Ollama $OLLAMA_VERSION on 127.0.0.1:11434"
OLLAMA_HOST=127.0.0.1:11434 nohup ollama serve >"$LOG_DIR/ollama.log" 2>&1 &
for _ in $(seq 1 120); do
  curl -sf http://127.0.0.1:11434/api/version >/dev/null && break
  sleep 1
done
if ! curl -sf http://127.0.0.1:11434/api/version >/dev/null; then
  tail -n 50 "$LOG_DIR/ollama.log"
  fail "Ollama did not start within 120 s"
fi

# 4. Models: download, create, verify against the lock, warm up.
if ! "$VENV/bin/python" -c "import huggingface_hub" >/dev/null 2>&1; then
  log "creating the provisioning venv"
  python3 -m venv "$VENV" || fail "python3 -m venv failed"
  "$VENV/bin/pip" install -q --disable-pip-version-check "huggingface_hub==$HF_HUB_VERSION" \
    || fail "installing huggingface_hub failed"
fi
log "provisioning models"
"$VENV/bin/python" "$HERE/provision.py" --lock "$LOCK" --models-dir "$QGEN_MODELS_DIR" \
  --report "$LOG_DIR/provision.json" || fail "provisioning failed (see the lines above)"

# 5. The gateway, in the foreground: the container lives as long as it does.
log "opening the gateway on port $PORT"
exec python3 "$HERE/gateway.py" --host 0.0.0.0 --port "$PORT" --upstream http://127.0.0.1:11434
