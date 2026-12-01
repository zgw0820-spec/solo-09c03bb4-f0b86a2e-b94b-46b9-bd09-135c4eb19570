#!/usr/bin/env bash
# Restart ONLY the API process inside the running Compose `api` service.
#
# Unlike `docker compose restart api` (which stops/starts the container and
# recreates its IPC namespace, losing /dev/shm/gsbmask-*), this signals the
# uvicorn process that the container's supervisor loop (docker/entrypoint.sh)
# restarts in place.  The IPC namespace and the durable slot segments survive,
# so the new API reconciles records vs bytes and keeps original result ids and
# claim tokens working.
#
# Usage:
#   scripts/restart_api.sh            # graceful SIGTERM restart
#   scripts/restart_api.sh --kill     # SIGKILL: simulate an abnormal crash
#   scripts/restart_api.sh --service reviewer   # (rarely needed)
set -euo pipefail

cd "$(dirname "$0")/.."

MODE="term"
SERVICE="api"
while [ $# -gt 0 ]; do
  case "$1" in
    --kill) MODE="kill"; shift ;;
    --service) SERVICE="${2:?}"; shift 2 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

PIDFILE="${GSB_UVICORN_PIDFILE:-/run/gsb-uvicorn.pid}"
if [ "${MODE}" = "kill" ]; then
  SIGNAL="KILL"
  LABEL="SIGKILL (abnormal exit)"
else
  SIGNAL="TERM"
  LABEL="SIGTERM (graceful)"
fi

echo ">> restarting uvicorn in compose service '${SERVICE}' with ${LABEL}"
docker compose exec -T "${SERVICE}" /bin/sh -c "kill -${SIGNAL} \$(cat '${PIDFILE}')"

echo ">> waiting for http://localhost:8000/health ..."
for i in $(seq 1 90); do
  if curl -fsS --max-time 2 http://localhost:8000/health >/dev/null 2>&1; then
    echo ">> API healthy again after ~$((i / 2))s (attempt ${i})"
    echo ">> surviving IPC segments in the container:"
    docker compose exec -T "${SERVICE}" /bin/sh -c 'ls -1 /dev/shm/gsbmask-* 2>/dev/null || true'
    exit 0
  fi
  sleep 0.5
done

echo ">> ERROR: API did not become healthy within 45s" >&2
echo ">> last api logs:" >&2
docker compose logs --tail=40 "${SERVICE}" >&2 || true
exit 1
