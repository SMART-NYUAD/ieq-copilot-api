#!/usr/bin/env bash
#
# Rebuild and restart the deployed service, then prove it came back.
#
# Invoked by the `deploy` job in .github/workflows/ci.yml, after that job has already
# reset the working copy to the commit under deployment. It is also safe to run by hand
# from the deployment directory.
#
# The health check is the point of this script. `docker compose up -d` reports success
# once the container is *started*, which says nothing about whether the application
# inside it came up: an import error, a missing environment variable, or a syntax error
# picked up by uvicorn's reloader all produce a running container serving nothing. Without
# a check, that state is reported to GitHub as a green deploy and discovered by a user.
#
# Environment:
#   COMPOSE_SERVICE  compose service to wait on          (default: rag-api)
#   HEALTH_URL       endpoint that must return 2xx       (default: http://localhost:8001/health)
#   HEALTH_TIMEOUT   seconds to wait for it              (default: 180)
#   ROLLBACK_SHA     commit to restore if the check fails (default: unset — no rollback)

set -euo pipefail

# Docker lives in /snap/bin here, which a systemd service's PATH does not include.
export PATH="/snap/bin:/usr/local/bin:/usr/bin:/bin:${PATH}"

COMPOSE_SERVICE="${COMPOSE_SERVICE:-rag-api}"
HEALTH_URL="${HEALTH_URL:-http://localhost:8001/health}"
HEALTH_TIMEOUT="${HEALTH_TIMEOUT:-180}"
ROLLBACK_SHA="${ROLLBACK_SHA:-}"

cd "$(dirname "$0")/.."

log() { printf '[deploy] %s\n' "$*"; }

bring_up() {
  # --build is cheap when nothing relevant changed: the expensive layer is the embedding
  # model download, and the Dockerfile orders it before `COPY . .` precisely so an
  # ordinary code change reuses it from cache. Rebuilding unconditionally means a change
  # to requirements.txt or the Dockerfile itself deploys correctly without anyone having
  # to remember that it needs different handling.
  docker compose up -d --build "$COMPOSE_SERVICE"
}

wait_for_health() {
  # `started` rather than a bare $SECONDS in the message: $SECONDS counts from the start of
  # the *script*, which includes the image build, so a nine-second wait was being reported
  # as "healthy after 227s" — a number larger than HEALTH_TIMEOUT itself, and the one line
  # someone reads first when a deploy is being investigated.
  local started=$SECONDS
  local deadline=$((SECONDS + HEALTH_TIMEOUT))
  local code=""
  while ((SECONDS < deadline)); do
    code="$(curl -fsS -o /dev/null -w '%{http_code}' --max-time 5 "$HEALTH_URL" 2>/dev/null || true)"
    if [[ "$code" =~ ^2 ]]; then
      log "healthy: ${HEALTH_URL} returned ${code} after $((SECONDS - started))s"
      return 0
    fi
    sleep 3
  done
  log "UNHEALTHY: ${HEALTH_URL} did not return 2xx within ${HEALTH_TIMEOUT}s (last: ${code:-no response})"
  return 1
}

dump_logs() {
  log "last 80 log lines from ${COMPOSE_SERVICE}:"
  docker compose logs --tail 80 "$COMPOSE_SERVICE" 2>&1 || true
}

log "deploying $(git rev-parse --short HEAD) ($(git log -1 --format=%s))"
bring_up

if wait_for_health; then
  # Images accumulate one dangling layer set per deploy otherwise, and this box is shared
  # with a couple of dozen other containers. Pruned only on success, so a failed deploy
  # leaves the previous image intact for the rollback below.
  docker image prune -f >/dev/null 2>&1 || true
  log "deploy complete"
  exit 0
fi

dump_logs

if [[ -z "$ROLLBACK_SHA" ]]; then
  log "no ROLLBACK_SHA provided — leaving the tree at the failed commit for inspection"
  exit 1
fi

if [[ "$ROLLBACK_SHA" == "$(git rev-parse HEAD)" ]]; then
  log "already at ROLLBACK_SHA — nothing to roll back to"
  exit 1
fi

log "rolling back to ${ROLLBACK_SHA}"
git reset --hard "$ROLLBACK_SHA"
bring_up

if wait_for_health; then
  log "rollback succeeded; the service is serving ${ROLLBACK_SHA} and the deploy is marked failed"
else
  # Worth distinguishing loudly: the new commit is no longer the suspect, so the cause is
  # more likely the environment (Postgres, Ollama, the sensor API) than the code.
  log "ROLLBACK ALSO FAILED — the service is down and the previous commit does not fix it"
  dump_logs
fi
exit 1
