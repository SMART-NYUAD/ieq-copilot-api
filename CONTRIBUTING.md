# Contributing Guide

## Development Setup

1. Create and activate a virtual environment.
2. Install dependencies:
   - `pip install -r requirements-dev.txt`
3. Copy env template:
   - `cp .env.example .env`
4. Configure local services (Postgres + Ollama) and database access in `.env` (`DATABASE_URL` or `DB_*`).
5. Preferred local runtime is Docker Compose with hot reload.

## Running the API

- Preferred (Docker + hot reload):
  - `docker compose up --build`
- Stop Docker runtime:
  - `docker compose down`
- View logs:
  - `docker compose logs -f rag-api`
- Optional direct Python runtime from this directory:
  - `python rag_api_server.py`
- Optional explicit host/port:
  - `python rag_api_server.py 8001 0.0.0.0`

## Running Tests

Run all tests:

- `python -m unittest discover -s tests -p "test_*.py"`

Tests must not reach the network — stub the sensor API with
`tests/fake_sensor_api.FakeSensorApiMixin`. Verify with:

- `python scripts/check_tests_hermetic.py`

## Coding Standards

- Keep endpoint handlers thin; business logic belongs in orchestration/executor modules.
- Add a new executor by writing one branch factory in `query_routing/query_orchestrator.py`.
  There is exactly one intent ladder (`plan_branch`); never add a second one to a renderer.
- Prefer tuning the router prompt over adding regex. Regex is emergency-only (`_fallback_plan`).
- Prefer focused comments for non-obvious behavior (heuristics, fallbacks, boundary handling).

## CI/CD

`main` is protected: it takes no direct pushes, and a pull request merges only once the
`tests` check is green. Work on a branch, open a PR, let CI run, merge.

`.github/workflows/ci.yml` holds both halves:

- **`tests`** runs on every PR and on `main`, on a GitHub-hosted runner, under Python 3.11
  (the version the Dockerfile uses). It runs `unittest discover` and
  `scripts/check_tests_hermetic.py`.
- **`deploy`** runs only on a *push to `main`* that passed `tests`, on the self-hosted
  runner on the SMART server. It resets the deployment tree at `/home/smart/RAG_API_SERVER`
  to the merged commit and runs `scripts/deploy.sh`.

The deploy is gated on `github.event_name == 'push'` as well as the ref. That is a security
boundary, not a tidiness one: this repository is public, so a fork's pull request must never
be able to select a runner inside the SMART network.

`scripts/deploy.sh` rebuilds the compose service, then polls `/health` for up to 180s. If
the service does not come back it dumps container logs and **rolls the tree back** to the
previously deployed commit, rebuilds, and still fails the job. `docker compose up -d`
returning successfully only means the container started, which is not the same as the
application being able to serve — an import error or a missing env var would otherwise be
reported to GitHub as a green deploy.

Consequences worth knowing:

- The server is a **mirror of `main`**, not a place to edit. Uncommitted changes in the
  deployment tree are printed to the Actions log and then discarded by `git reset --hard`.
- Untracked state (`.env`, `models/`, `data/`) is never touched — which is why the deploy
  job does not use `actions/checkout` and operates on the long-lived working copy instead.
- A new environment variable must be added to the server's `.env` **before** the PR that
  needs it merges, or the deploy will health-check fail and roll back.

## Pull Request Checklist

- Tests pass for touched areas.
- No lint errors in changed files.
- Public API behavior remains backward compatible unless intentionally changed.
- Docs are updated when behavior/contracts/settings change.
- New environment variables are reflected in `.env.example`.

