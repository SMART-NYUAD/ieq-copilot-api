"""Record/replay for the sensor API — the layer that makes a benchmark over live data re-runnable.

The problem this solves is specific: the readings change every minute, so a case whose
expected answer says "PM2.5 averaged 9.19" is wrong an hour after it was written, and a
score computed today cannot be compared against one computed last week. Freezing the
*data* is not enough either — ``extract_time_window`` reads ``time_windows.now()``, so
"today" resolves to a different window on every run and the recorded responses stop
matching the requests that ask for them.

So a cassette pins both halves:

  * every ``GET`` the sensor/predictions API served, keyed by URL + sorted query params
  * the wall-clock instant the recording was made, replayed through ``frozen_clock``

Recorded at the HTTP layer (``api_client._get_client``), not at the ``fetch_*`` helpers,
for the same reason ``fake_sensor_api`` does it there: row conversion, merging and
aggregation in ``api_client`` still run for real, so a bug in them is still visible. The
difference from ``fake_sensor_api`` is that these payloads are the building's real
readings rather than plainly-synthetic stubs, which is what makes them usable as ground
truth for numeric accuracy.

A replay miss is a hard error, never a silent passthrough to the network: a case that
quietly reached the live API would score against data nobody recorded.
"""

from __future__ import annotations

import hashlib
import json
import os
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest import mock

from executors.db_support import api_client
from executors.db_support import time_windows

FIXTURE_DIR = Path(__file__).resolve().parent.parent / "answer_eval_fixtures"

CASSETTE_FORMAT = 1


def _key(url: str, params: Optional[Dict[str, Any]]) -> str:
    """Interaction identity: the URL plus its query params, order-independent."""
    items = sorted((str(k), str(v)) for k, v in (params or {}).items())
    return url + "?" + "&".join(f"{k}={v}" for k, v in items)


def _short(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


class _Response:
    """The subset of ``httpx.Response`` ``api_client`` actually uses."""

    def __init__(self, payload: Any, status_code: int = 200):
        self._payload = payload
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"cassette replay: recorded status {self.status_code}")

    def json(self) -> Any:
        return self._payload


@dataclass
class Cassette:
    """A frozen snapshot of the sensor API at one instant."""

    snapshot_id: str
    recorded_at: str                       # ISO-8601, display timezone
    interactions: Dict[str, Any] = field(default_factory=dict)
    meta: Dict[str, Any] = field(default_factory=dict)

    # -- persistence ------------------------------------------------------
    @property
    def path(self) -> Path:
        return FIXTURE_DIR / f"{self.snapshot_id}.json"

    def save(self) -> Path:
        FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
        body = {
            "format": CASSETTE_FORMAT,
            "snapshot_id": self.snapshot_id,
            "recorded_at": self.recorded_at,
            "meta": self.meta,
            "interactions": self.interactions,
        }
        self.path.write_text(json.dumps(body, indent=1, sort_keys=True, default=str))
        return self.path

    @classmethod
    def load(cls, snapshot_id: str) -> "Cassette":
        path = FIXTURE_DIR / f"{snapshot_id}.json"
        if not path.exists():
            raise FileNotFoundError(
                f"no cassette {snapshot_id!r} at {path} — record one first:\n"
                f"    python tests/answer_eval.py --record {snapshot_id}"
            )
        body = json.loads(path.read_text())
        return cls(
            snapshot_id=body["snapshot_id"],
            recorded_at=body["recorded_at"],
            interactions=body.get("interactions") or {},
            meta=body.get("meta") or {},
        )

    @property
    def frozen_moment(self) -> datetime:
        return datetime.fromisoformat(self.recorded_at)

    def fingerprint(self) -> str:
        """Content hash — goes in the run artifact so a score names the data it scored."""
        blob = json.dumps(self.interactions, sort_keys=True, default=str)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


class _RecordingClient:
    """Passes GETs through to the real API and keeps what came back."""

    def __init__(self, cassette: Cassette, real_client):
        self.cassette = cassette
        self._real = real_client

    def get(self, url: str, params: Optional[Dict[str, Any]] = None, headers=None, **kwargs):
        resp = self._real.get(url, params=params, headers=headers, **kwargs)
        key = _key(url, params)
        try:
            payload = resp.json()
        except Exception:
            payload = None
        self.cassette.interactions[_short(key)] = {
            "key": key,
            "url": url,
            "params": dict(params or {}),
            "status_code": resp.status_code,
            "payload": payload,
        }
        return resp


class _ReplayingClient:
    """Serves GETs from the cassette; a miss is an error, never a network call."""

    def __init__(self, cassette: Cassette, strict: bool = True):
        self.cassette = cassette
        self.strict = strict
        self.misses: List[str] = []
        self.hits = 0

    def get(self, url: str, params: Optional[Dict[str, Any]] = None, headers=None, **kwargs):
        key = _key(url, params)
        entry = self.cassette.interactions.get(_short(key))
        if entry is None:
            self.misses.append(key)
            if self.strict:
                raise CassetteMiss(key)
            return _Response(None, status_code=599)
        self.hits += 1
        return _Response(entry.get("payload"), int(entry.get("status_code") or 200))


class CassetteMiss(RuntimeError):
    """A request nobody recorded. Re-record the snapshot rather than relaxing this."""

    def __init__(self, key: str):
        super().__init__(f"cassette miss: {key}")
        self.key = key


@contextmanager
def recording(snapshot_id: str, moment: Optional[datetime] = None, note: str = ""):
    """Drive the pipeline for real, capturing every sensor call at a pinned instant.

    The clock is frozen *during* recording as well as during replay, because the window
    parameters are part of the request key — record at a live clock and every replayed
    request asks for a window nobody recorded.
    """
    moment = moment or time_windows.now().replace(second=0, microsecond=0)
    cassette = Cassette(
        snapshot_id=snapshot_id,
        recorded_at=moment.isoformat(),
        meta={"note": note, "sensor_api": os.environ.get("SENSOR_API_BASE_URL", "")},
    )
    real = api_client._get_client()
    client = _RecordingClient(cassette, real)
    with mock.patch.object(api_client, "_get_client", return_value=client), \
         mock.patch.object(time_windows, "now", return_value=moment):
        yield cassette


@contextmanager
def replaying(cassette: Cassette, strict: bool = True):
    """Run the pipeline against a frozen snapshot, at the instant it was taken."""
    client = _ReplayingClient(cassette, strict=strict)
    moment = cassette.frozen_moment
    with mock.patch.object(api_client, "_get_client", return_value=client), \
         mock.patch.object(time_windows, "now", return_value=moment):
        yield client


def clear_api_cache() -> None:
    """Drop the in-process TTL cache so each case makes its own calls.

    Matters in both directions: in record mode a cached response is an interaction that
    never lands in the cassette, and in replay it hides a miss that would otherwise be
    reported.
    """
    api_client._RESPONSE_CACHE.clear()
