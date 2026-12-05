#!/usr/bin/env bash
# Updates the docs-rentgen service from the production branch of the origin remote.
# Run by rentgen-deploy.timer (see docs/SERVICE.md, "Обновление из ветки production").
#
# One run, in order: fetch the branch; skip documents-only changes; wait for the tests
# of the commit on GitHub; build the image; wait while a job is running; replace the
# container; check /health; go back to the old image when the new one does not answer.
# One line per event on stdout (journald). No keys, no addresses, no .env content.
#
# Settings (environment, all optional):
#   DEPLOY_BRANCH       branch to follow (production)
#   DEPLOY_HEALTH_WAIT  seconds to wait for /health after the start (300)
#   DEPLOY_POLL         seconds between two /health polls (5)
#   DEPLOY_REPO         owner/name on GitHub; by default taken from the origin remote
#   DEPLOY_GITHUB_API   GitHub API address (https://api.github.com)
#   RENTGEN_PORT        port of the service; by default the line in .env, else 8080
set -euo pipefail

BRANCH="${DEPLOY_BRANCH:-production}"
HEALTH_WAIT="${DEPLOY_HEALTH_WAIT:-300}"
POLL="${DEPLOY_POLL:-5}"
API="${DEPLOY_GITHUB_API:-https://api.github.com}"
SERVICE=rentgen            # compose service; the ollama profile is never touched
IMAGE=docs-rentgen         # image name from docker-compose.yml: tags local and previous
STATE_DIR=.deploy          # in the clone, ignored by git
STATE="$STATE_DIR/state"   # lines: deployed=<commit> and failed=<commit>
DOCKER_LOG="$STATE_DIR/docker.log"

# Python reads the JSON: jq may be missing on the server.
read -r -d '' PY_CHECKS <<'PY' || true
import json, re, sys
try:
    runs = json.load(sys.stdin)["check_runs"]
except Exception:
    print("unreachable")
    sys.exit(0)
runs = [r for r in runs if re.fullmatch(r"tests( \(.*\))?", r.get("name", ""))]
if not runs or any(r.get("status") != "completed" for r in runs):
    print("pending")
elif any(r.get("conclusion") not in ("success", "cancelled") for r in runs):
    print("failed")
elif any(r.get("conclusion") == "cancelled" for r in runs):
    print("cancelled")  # superseded by a newer run: not a verdict on the commit
else:
    print("success")
PY
read -r -d '' PY_KEY <<'PY' || true
import json, sys
try:
    value = json.load(sys.stdin).get(sys.argv[1])
except Exception:
    value = None
if isinstance(value, bool):
    value = str(value).lower()
print("" if value is None else value)
PY

log() { printf 'deploy: %s\n' "$*"; }
short() { printf '%s' "${1:0:7}"; }

state_deployed() {
    [ -f "$STATE" ] || return 0
    sed -n 's/^deployed=//p' "$STATE" | tail -n 1
}
state_set_deployed() {
    { [ -f "$STATE" ] && grep -v '^deployed=' "$STATE" || true; printf 'deployed=%s\n' "$1"; } > "$STATE.tmp"
    mv "$STATE.tmp" "$STATE"
}
is_failed() { [ -f "$STATE" ] && grep -qxF "failed=$1" "$STATE"; }
mark_failed() { printf 'failed=%s\n' "$1" >> "$STATE"; }

# stdin: changed file names; success when none of them needs a new image
only_docs() {
    local f
    while IFS= read -r f; do
        case "$f" in
            '' | docs/* | tests/* | bench/* | .beads/* | .github/* | *.md) ;;
            *) return 1 ;;
        esac
    done
}

repo_slug() {
    if [ -n "${DEPLOY_REPO:-}" ]; then printf '%s' "$DEPLOY_REPO"; return 0; fi
    local url
    url=$(git remote get-url origin)
    case "$url" in *github.com[:/]*) ;; *) return 1 ;; esac
    url=${url#*github.com[:/]}
    printf '%s' "${url%.git}"
}

# $1 = owner/name, $2 = commit; prints success | failed | pending | unreachable
tests_result() {
    local body
    body=$(curl -fsS --max-time 30 -H 'Accept: application/vnd.github+json' \
        "$API/repos/$1/commits/$2/check-runs?per_page=100" 2>/dev/null) || { echo unreachable; return 0; }
    printf '%s' "$body" | python3 -c "$PY_CHECKS" || echo unreachable
}

service_port() {
    local port="${RENTGEN_PORT:-}"
    if [ -z "$port" ] && [ -f .env ]; then
        port=$(sed -n 's/^RENTGEN_PORT=//p' .env | tail -n 1 | tr -d "\"' \r")
    fi
    case "$port" in '' | *[!0-9]*) port=8080 ;; esac
    printf '%s' "$port"
}

# $1 = key; prints its value from /health, or nothing when the service does not answer
health_get() {
    curl -fsS --max-time 5 "http://127.0.0.1:$PORT/health" 2>/dev/null \
        | python3 -c "$PY_KEY" "$1" 2>/dev/null || true
}

# the image of the running container, not of the tag: the tag already points to the new build
# $1 = image reference; prints its id
image_id() { docker image inspect --format '{{.Id}}' "$1" 2>/dev/null || true; }

running_image() {
    local id
    id=$(docker compose ps -q "$SERVICE" 2>/dev/null | head -n 1) || true
    [ -n "$id" ] || return 0
    docker inspect --format '{{.Image}}' "$id" 2>/dev/null || true
}

back_to_deployed() {
    [ -z "$deployed" ] || git checkout --quiet --detach "$deployed" || true
}

# $1 = commit; success when /health says ok and names this commit within HEALTH_WAIT seconds
wait_healthy() {
    local deadline=$((SECONDS + HEALTH_WAIT))
    while :; do
        if [ "$(health_get status)" = ok ] && [ "$(health_get version)" = "$1" ]; then return 0; fi
        [ "$SECONDS" -lt "$deadline" ] || return 1
        sleep "$POLL"
    done
}

rollback() {
    back_to_deployed
    mark_failed "$new"
    if [ "$previous_tagged" = 1 ] \
        && docker tag "$IMAGE:previous" "$IMAGE:local" \
        && docker compose up -d --no-build "$SERVICE" >> "$DOCKER_LOG" 2>&1; then
        log "rollback: $(short "$new") did not come up, the previous image is back"
    else
        log "rollback: $(short "$new") did not come up and there is no previous image to return to"
    fi
    return 1
}

main() {
    cd "$(dirname "${BASH_SOURCE[0]}")/.."
    command -v python3 > /dev/null || { log "error: python3 not found"; return 1; }
    mkdir -p "$STATE_DIR"
    exec 9> "$STATE_DIR/lock"
    flock -n 9 || { log "skip: another run is active"; return 0; }

    git fetch --quiet origin "+refs/heads/$BRANCH:refs/remotes/origin/$BRANCH" \
        || { log "error: git fetch failed"; return 1; }
    new=$(git rev-parse "refs/remotes/origin/$BRANCH")
    deployed=$(state_deployed)
    [ "$new" != "$deployed" ] || return 0
    if is_failed "$new"; then return 0; fi
    local label
    label=$(short "$new")

    local files
    if [ -n "$deployed" ] && files=$(git diff --name-only --no-renames "$deployed" "$new" 2>/dev/null) \
        && only_docs <<< "$files"; then
        git checkout --quiet --detach "$new"
        state_set_deployed "$new"
        log "skip: $label changes only documents, tests and tracker files"
        return 0
    fi

    local slug
    slug=$(repo_slug) || { log "error: the GitHub repository is not known (set DEPLOY_REPO)"; return 1; }
    case "$(tests_result "$slug" "$new")" in
        success) ;;
        failed) mark_failed "$new"; log "skip: tests of $label failed"; return 0 ;;
        cancelled) log "wait: tests cancelled, re-run them on GitHub"; return 0 ;;
        pending) log "wait: tests of $label are not finished"; return 0 ;;
        *) log "wait: GitHub did not answer"; return 0 ;;
    esac

    PORT=$(service_port)
    : > "$DOCKER_LOG"
    git checkout --quiet --detach "$new" || { log "error: checkout of $label failed"; return 1; }
    if ! RENTGEN_VERSION="$new" docker compose build "$SERVICE" >> "$DOCKER_LOG" 2>&1; then
        back_to_deployed
        mark_failed "$new"
        log "error: build of $label failed (details in $DOCKER_LOG)"
        return 1
    fi

    if [ "$(health_get busy)" = true ]; then
        log "wait: a job is running, $label is built and waits"
        return 0
    fi

    previous_tagged=0
    local image
    image=$(running_image)
    if [ -n "$image" ] && [ "$image" = "$(image_id "$IMAGE:local")" ]; then
        # an earlier run died after "up -d": the container already runs this build, keep the old previous
        docker image inspect "$IMAGE:previous" > /dev/null 2>&1 && previous_tagged=1
    elif [ -n "$image" ] && docker tag "$image" "$IMAGE:previous"; then
        previous_tagged=1
    fi
    log "start: $label"
    if docker compose up -d --no-build "$SERVICE" >> "$DOCKER_LOG" 2>&1 && wait_healthy "$new"; then
        state_set_deployed "$new"
        log "deployed: $label"
        return 0
    fi
    rollback
}

# The file may be replaced by the checkout while it runs: bash must not read on after main.
main "$@"
exit $?
