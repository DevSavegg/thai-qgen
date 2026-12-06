"""
What GET /api/health reports about model inference: where the model server is, whether it
answers, and which models it holds.

inference_status() asks the model server's model list (`GET <url>/api/tags`) with a short
timeout. That call lists models; it never loads or runs one, so a health check costs the GPU
nothing. The request is built by qgen.remote, the same code the model clients use, so it goes to
the server jobs use now, with the same bearer token:

- QGEN_OLLAMA_URL on this machine (default http://127.0.0.1:11434): a plain request, `backend`
  "local".
- QGEN_OLLAMA_URL on another host: the request carries `Authorization: Bearer <QGEN_OLLAMA_TOKEN>`
  (the remote gateway answers 401 without it), `backend` "remote". With QGEN_OLLAMA_FALLBACK_URL
  set and the remote server down, the fallback is asked instead and `backend` is "local", which is
  what new jobs use at that moment.

Each listed model has digest_match: null while no digest is pinned for it, else whether the
server's digest equals the one in deploy/runpod/models.lock.json (QGEN_MODELS_LOCK overrides
the path). Digests are compared only for a remote server; a local server pins none, so its models
are always null.

The reply never contains the token. Its shape is the "Inference" schema of docs/api/openapi.yaml.
GET /api/health is public, so the route lists the model names only to a signed-in owner; anyone
else gets public_view(), without them (the server may hold models that have nothing to do with
the app, such as private fine-tunes).

Tuning knobs: PROBE_TIMEOUT_S.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import httpx

from qgen import remote

PROBE_TIMEOUT_S = 2.0
"""How long the health check waits for the model server's model list, in seconds."""

PUBLIC_FIELDS = ("backend", "reachable", "round_trip_ms")
"""The inference fields every caller of GET /api/health gets; the model list is the owner's."""


def _pinned_digests(tags: dict[str, Any], lock_path: Path) -> dict[str, bool]:
    """
    Compares the server's model digests with the lock.

    @param tags the remote server's /api/tags reply
    @param lock_path the models.lock.json to compare with
    @return locked model name -> whether the server's digest matches the lock; empty when the
            lock cannot be read
    """
    try:
        return {check.name: check.state == "match"
                for check in remote.check_models(tags, remote.load_lock(lock_path))}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def inference_status(timeout_s: float = PROBE_TIMEOUT_S, *,
                     transport: httpx.BaseTransport | None = None) -> dict[str, Any]:
    """
    Checks the model server the jobs use now (see the module docstring).

    @param timeout_s how long to wait for the model list
    @param transport replacement transport (tests)
    @return {backend: "local" | "remote", reachable, round_trip_ms (null when unreachable),
            models: [{name, digest_match (null: no pinned digest)}]}; never raises
    """
    config = remote.RemoteConfig.from_env()
    binding = remote.bind(config=config, transport=transport)
    backend = "remote" if binding.remote else "local"
    started = time.perf_counter()
    try:
        tags = remote.fetch_tags(binding, transport=transport, timeout=timeout_s)
        listed = tags.get("models") or []
    except (remote.RemoteError, ValueError, AttributeError):
        return {"backend": backend, "reachable": False, "round_trip_ms": None, "models": []}
    round_trip_ms = round((time.perf_counter() - started) * 1000, 1)
    pinned = _pinned_digests(tags, config.lock_path) if binding.remote else {}
    models = []
    for model in listed if isinstance(listed, list) else []:
        name = (model.get("name") or model.get("model")) if isinstance(model, dict) else None
        if name:
            models.append({"name": str(name),
                           "digest_match": pinned.get(remote.normalize_name(str(name)))})
    return {"backend": backend, "reachable": True, "round_trip_ms": round_trip_ms,
            "models": models}


def public_view(status: dict[str, Any]) -> dict[str, Any]:
    """
    Strips an inference status down to what a caller who is not the owner may see.

    @param status an inference_status() result
    @return the same status with only PUBLIC_FIELDS (no model names)
    """
    return {key: status.get(key) for key in PUBLIC_FIELDS}
