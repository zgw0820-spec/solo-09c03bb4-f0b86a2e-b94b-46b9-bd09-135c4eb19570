#!/bin/sh
# Supervise the uvicorn API *process* inside the api container.
#
# The container (and therefore its Linux IPC namespace and the /dev/shm
# segments holding the two slot records) stays alive across uvicorn exits:
# whenever the API process dies -- graceful SIGTERM from the restart helper or
# SIGKILL from an abnormal crash -- this loop starts a fresh uvicorn, which
# reconciles the durable slot records at startup.
#
# Restarting the whole container (`docker compose restart api` /
# `docker restart`) instead tears down and recreates the IPC namespace and is
# NOT the recovery path; use scripts/restart_api.sh.
set -u

PIDFILE="${GSB_UVICORN_PIDFILE:-/run/gsb-uvicorn.pid}"
PORT="${PORT:-8000}"

while true; do
  echo "[gsb-entrypoint] $(date -u +%Y-%m-%dT%H:%M:%SZ) starting uvicorn on 0.0.0.0:${PORT}"
  python -m uvicorn app.main:app --host 0.0.0.0 --port "${PORT}" &
  UV_PID=$!
  echo "${UV_PID}" > "${PIDFILE}" 2>/dev/null || {
    PIDFILE="/tmp/gsb-uvicorn.pid"
    echo "${UV_PID}" > "${PIDFILE}"
  }

  wait "${UV_PID}"
  RC=$?
  echo "[gsb-entrypoint] uvicorn pid=${UV_PID} exited rc=${RC} at $(date -u +%H:%M:%S)Z; " \
       "restarting in 1s (container + IPC namespace retained)"
  sleep 1
done
