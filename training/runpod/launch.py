"""
Creates, lists, inspects and terminates the RunPod pod we train on, through the RunPod REST API v2.

    uv run python training/runpod/launch.py --dry-run create          # print the request, send nothing
    uv run python training/runpod/launch.py create --wait             # A100 80GB, Community Cloud
    uv run python training/runpod/launch.py create --gpu h100 --gpu a100 --cloud SECURE
    uv run python training/runpod/launch.py list
    uv run python training/runpod/launch.py get <pod-id>              # SSH/SCP host and port
    uv run python training/runpod/launch.py terminate <pod-id>        # asks you to type the id
    uv run python training/runpod/launch.py gpus                      # catalog: price and stock

API: https://docs.runpod.io/api-reference-v2/overview, create:
https://docs.runpod.io/api-reference-v2/pods/create-a-pod, OpenAPI:
https://api.runpod.io/v2/openapi.json (version 2.0.0, read on 2026-11-07). The v1 API
(https://rest.runpod.io/v1, docs.runpod.io/api-reference/pods/POST/pods) is still documented; v2
is the one RunPod's own tooling migrates to.

The API key comes from RUNPOD_API_KEY in the environment or in the repo's .env; it is never
printed. SSH: the pod gets our public key as the PUBLIC_KEY variable (RunPod's official images
put it in authorized_keys and start sshd) and exposes 22/tcp, so `get` shows a direct
host:port that scp and rsync can use (RunPod's SSH proxy can't carry scp). The key is read from
PUBLIC_KEY, or from --public-key-file (default ~/.ssh/id_ed25519.pub, then id_rsa.pub).

A pod costs money from creation until it is terminated, stopped or not. Terminate it as soon as
the GGUF is downloaded (training/runpod/README.md).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[2]

API_BASE = "https://api.runpod.io"
"""RunPod REST API v2 host; paths start with /v2."""

DEFAULT_GPUS = ["rtx6000ada", "a100", "a100-sxm"]
"""GPU types tried in order until one has capacity (--gpu overrides). First run: the
RTX 6000 Ada 48 GB ($0.74/h) trained our set at 1,465 tokens/s with 12.9 GB peak, and the whole
pod session cost about $0.65; most billed time (setup, export, download) doesn't depend on the GPU,
so the cheaper card costs less per run than an A100 ($1.19-1.39/h), which had no capacity then."""

GPU_ALIASES = {
    "a100": "NVIDIA A100 80GB PCIe",
    "a100-sxm": "NVIDIA A100-SXM4-80GB",
    "h100": "NVIDIA H100 80GB HBM3",
    "h100-pcie": "NVIDIA H100 PCIe",
    "4090": "NVIDIA GeForce RTX 4090",
    "rtx6000ada": "NVIDIA RTX 6000 Ada Generation",
}
"""Short names for GPU type ids (ids from the API's GPU catalog and OpenAPI examples)."""

DEFAULT_CLOUD = "COMMUNITY"
"""COMMUNITY (cheaper, community hosts, no network volumes) or SECURE."""

DEFAULT_IMAGE = "runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404"
"""RunPod's official PyTorch image (Oct 2025). setup.sh installs its own pinned torch in a venv;
the image supplies CUDA 12.8, sshd and the PUBLIC_KEY convention."""

MIN_CUDA_VERSION = "12.8"
"""Host driver must support at least this CUDA version: the image is built on CUDA 12.8.1."""

DEFAULT_CONTAINER_DISK_GB = 40
"""Ephemeral container disk (wiped on restart); only the OS, apt and temp files live here."""

DEFAULT_VOLUME_GB = 80
"""Persistent /workspace disk: venvs ~8 GB, HF cache 8 GB, merged model 8 GB, GGUFs 15 GB,
llama.cpp and converter venv ~3 GB, checkpoints ~1 GB; the rest is headroom."""

DEFAULT_PORTS = ["22/tcp", "8888/http"]
"""22/tcp for direct SSH/SCP; 8888/http for JupyterLab if we want it."""

DEFAULT_NAME = "qgen-lora"
"""Pod name shown in the console."""

WAIT_TIMEOUT_S = 900
"""--wait gives up after this many seconds (image pull on a new host can take minutes)."""

WAIT_POLL_S = 10
"""Seconds between status polls with --wait."""

RETRY_NEXT_GPU = {400, 403}
"""Create statuses that mean "try the next GPU type" (no capacity, or no access to that pool)."""


class RunPodError(RuntimeError):
    """Raised when the API rejects a request or can't be reached."""


def read_api_key(env: dict[str, str] | None = None, dotenv: Path = ROOT / ".env") -> str | None:
    """
    Finds the RunPod API key without ever printing it.

    @param env environment to read (default os.environ)
    @param dotenv .env file to fall back to
    @return the key, or None if neither place has RUNPOD_API_KEY
    """
    env = os.environ if env is None else env
    if env.get("RUNPOD_API_KEY"):
        return env["RUNPOD_API_KEY"].strip()
    if dotenv.is_file():
        for line in dotenv.read_text(encoding="utf-8").splitlines():
            key, sep, value = line.strip().partition("=")
            if sep and key.strip() == "RUNPOD_API_KEY":
                return value.strip().strip('"').strip("'") or None
    return None


def read_public_key(path: Path | None, env: dict[str, str] | None = None) -> str | None:
    """
    Finds the SSH public key the pod should trust.

    @param path explicit .pub file, or None to try ~/.ssh/id_ed25519.pub then ~/.ssh/id_rsa.pub
    @param env environment to read PUBLIC_KEY from (default os.environ)
    @return the key line, or None if none is found
    """
    env = os.environ if env is None else env
    if env.get("PUBLIC_KEY"):
        return env["PUBLIC_KEY"].strip()
    candidates = [path] if path else [Path.home() / ".ssh" / "id_ed25519.pub", Path.home() / ".ssh" / "id_rsa.pub"]
    for candidate in candidates:
        if candidate and candidate.is_file():
            return candidate.read_text(encoding="utf-8").strip()
    return None


def resolve_gpu(name: str) -> str:
    """
    @param name a GPU_ALIASES key or an exact RunPod GPU type id
    @return the GPU type id
    """
    return GPU_ALIASES.get(name.lower(), name)


def build_create_body(
    *,
    gpu_id: str,
    public_key: str | None,
    name: str = DEFAULT_NAME,
    cloud: str = DEFAULT_CLOUD,
    image: str = DEFAULT_IMAGE,
    container_disk_gb: int = DEFAULT_CONTAINER_DISK_GB,
    volume_gb: int = DEFAULT_VOLUME_GB,
    ports: list[str] | None = None,
    gpu_count: int = 1,
) -> dict[str, Any]:
    """
    Builds the POST /v2/pods body (CreatePodRequest).

    @param gpu_id RunPod GPU type id
    @param public_key SSH public key for the PUBLIC_KEY variable, or None for no SSH
    @param name pod name
    @param cloud "COMMUNITY" or "SECURE"
    @param image container image
    @param container_disk_gb ephemeral container disk
    @param volume_gb persistent /workspace disk
    @param ports exposed ports, "port/protocol"
    @param gpu_count GPUs on the pod
    @return the request body
    """
    env = {"HF_HOME": "/workspace/hf-cache", "PYTHONUNBUFFERED": "1"}
    if public_key:
        env["PUBLIC_KEY"] = public_key
    return {
        "name": name,
        "image": image,
        "cloud": cloud,
        "gpu": {"id": gpu_id, "count": gpu_count, "minCudaVersion": MIN_CUDA_VERSION},
        "disk": container_disk_gb,
        "mounts": {"persistent": {"size": volume_gb, "path": "/workspace"}},
        "ports": ports or list(DEFAULT_PORTS),
        "env": env,
        "startSsh": True,
    }


def redact(body: Any) -> Any:
    """
    Shortens the public key in a request body for printing (its comment is often an email).

    @param body a request body
    @return a copy safe to print
    """
    if not isinstance(body, dict):
        return body
    safe = json.loads(json.dumps(body))
    key = safe.get("env", {}).get("PUBLIC_KEY")
    if key:
        kind, _, rest = key.partition(" ")
        safe["env"]["PUBLIC_KEY"] = f"{kind} {rest[:12]}... ({len(key)} chars)"
    return safe


class RunPodClient:
    """
    Minimal client for the pod endpoints of the RunPod REST API v2.

    @param api_key RunPod API key (Bearer token), or None in dry-run mode
    @param dry_run print each request instead of sending it
    @param base_url API host
    @param transport replacement httpx transport, used by tests
    """

    def __init__(self, api_key: str | None, *, dry_run: bool = False, base_url: str = API_BASE,
                 transport: httpx.BaseTransport | None = None):
        self.dry_run = dry_run
        self.base_url = base_url
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._http = httpx.Client(base_url=base_url, headers=headers, timeout=60.0, transport=transport)

    def request(self, method: str, path: str, *, body: Any = None, params: dict | None = None) -> Any:
        """
        Sends one request, or prints it in dry-run mode.

        @param method HTTP method
        @param path path under the API host, e.g. /v2/pods
        @param body JSON body or None
        @param params query parameters or None
        @return the decoded JSON reply, None for 204, or None in dry-run mode
        @throws RunPodError if the API answers with an error status or can't be reached
        """
        if self.dry_run:
            query = "?" + "&".join(f"{k}={v}" for k, v in (params or {}).items()) if params else ""
            print(f"DRY RUN: {method} {self.base_url}{path}{query}")
            print("Authorization: Bearer <RUNPOD_API_KEY, not shown>")
            if body is not None:
                print(json.dumps(redact(body), indent=2))
            return None
        try:
            resp = self._http.request(method, path, json=body, params=params)
        except httpx.HTTPError as e:
            raise RunPodError(f"{method} {path}: {e}") from e
        if resp.status_code == 204:
            return None
        if not resp.is_success:
            raise RunPodError(f"{method} {path} -> {resp.status_code}: {_problem(resp)}")
        return resp.json()

    def create_pod(self, bodies: list[dict]) -> dict | None:
        """
        Creates a pod from the first body whose GPU type has capacity.

        @param bodies one create body per GPU type, in order of preference
        @return the created pod, or None in dry-run mode
        @throws RunPodError if every GPU type fails, or on an error that no other GPU can fix
        """
        last_error = None
        for body in bodies:
            try:
                return self.request("POST", "/v2/pods", body=body)
            except RunPodError as e:
                status = _status_of(e)
                if status not in RETRY_NEXT_GPU:
                    raise
                print(f"{body['gpu']['id']}: {e}; trying the next GPU type", file=sys.stderr)
                last_error = e
        raise RunPodError(f"no GPU type could be placed: {last_error}")

    def list_pods(self) -> list[dict]:
        """
        @return the account's pods (first page, up to 1000), or [] in dry-run mode
        """
        data = self.request("GET", "/v2/pods")
        return (data or {}).get("pods", [])

    def get_pod(self, pod_id: str) -> dict | None:
        """
        @param pod_id the pod id
        @return the pod, with its live ssh.direct mapping, or None in dry-run mode
        """
        return self.request("GET", f"/v2/pods/{pod_id}")

    def terminate_pod(self, pod_id: str) -> None:
        """
        Terminates and deletes a pod, destroying its /workspace volume.

        @param pod_id the pod id
        """
        self.request("DELETE", f"/v2/pods/{pod_id}")

    def gpu_catalog(self, cloud: str) -> list[dict]:
        """
        @param cloud "COMMUNITY" or "SECURE"
        @return GPU types with prices and pod stock, or [] in dry-run mode
        """
        data = self.request("GET", "/v2/catalog/gpus",
                            params={"include": "AVAILABILITY", "product": "POD", "cloud": cloud})
        return (data or {}).get("gpus", [])


def _problem(resp: httpx.Response) -> str:
    """
    @param resp an error response
    @return the API's problem detail (title, detail, validation errors) as one line
    """
    try:
        data = resp.json()
    except ValueError:
        return resp.text[:300]
    parts = [str(data.get("title", "")), str(data.get("detail", ""))] + list(data.get("errors") or [])
    return "; ".join(p for p in parts if p)


def _status_of(error: RunPodError) -> int | None:
    """
    @param error a RunPodError from RunPodClient.request
    @return the HTTP status in its message, or None
    """
    text = str(error)
    if "-> " not in text:
        return None
    try:
        return int(text.split("-> ", 1)[1].split(":", 1)[0])
    except ValueError:
        return None


def describe_pod(pod: dict) -> str:
    """
    @param pod a pod from the API
    @return one line with id, name, status, GPU, cost per hour and SSH commands
    """
    ssh = pod.get("ssh") or {}
    direct, proxy = ssh.get("direct"), ssh.get("proxy")
    gpu = (pod.get("gpu") or {}).get("id", "?")
    line = (f"{pod.get('id')}  {pod.get('name')}  {pod.get('status')}  {gpu}  "
            f"${pod.get('cost')}/h  {pod.get('cloud')}  {pod.get('dataCenterId')}")
    if direct:
        line += (f"\n  ssh: {direct['command']}"
                 f"\n  scp: scp -P {direct['port']} <file> {direct['username']}@{direct['host']}:/workspace/")
    elif proxy:
        line += f"\n  ssh (proxy, no scp): {proxy['command']}  -- run `get {pod.get('id')}` for the direct port"
    return line


def wait_until_running(client: RunPodClient, pod_id: str, timeout_s: int = WAIT_TIMEOUT_S) -> dict:
    """
    Polls a pod until it runs and has a direct SSH mapping.

    @param client the API client
    @param pod_id the pod id
    @param timeout_s how long to wait
    @return the running pod
    @throws RunPodError if the pod fails or doesn't come up in time
    """
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        pod = client.get_pod(pod_id) or {}
        status = pod.get("status")
        if status in ("ERROR", "TERMINATED", "EXITED"):
            raise RunPodError(f"pod {pod_id} is {status}")
        if status == "RUNNING" and (pod.get("ssh") or {}).get("direct"):
            return pod
        print(f"  {pod_id}: {status}...", file=sys.stderr)
        time.sleep(WAIT_POLL_S)
    raise RunPodError(f"pod {pod_id} not running after {timeout_s} s (it is still billed: terminate it)")


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """
    @param argv command-line arguments, or None for sys.argv
    @return the parsed arguments
    """
    p = argparse.ArgumentParser(description="Manage the training pod (RunPod REST API v2).")
    p.add_argument("--dry-run", action="store_true", help="print requests, send nothing")
    sub = p.add_subparsers(dest="command", required=True)
    create = sub.add_parser("create", help="create the training pod")
    create.add_argument("--gpu", action="append", help=f"GPU alias {sorted(GPU_ALIASES)} or id; repeat to fall back")
    create.add_argument("--gpu-count", type=int, default=1)
    create.add_argument("--cloud", choices=["COMMUNITY", "SECURE"], default=DEFAULT_CLOUD)
    create.add_argument("--image", default=DEFAULT_IMAGE)
    create.add_argument("--disk", type=int, default=DEFAULT_CONTAINER_DISK_GB, help="container disk, GB")
    create.add_argument("--volume", type=int, default=DEFAULT_VOLUME_GB, help="/workspace volume, GB")
    create.add_argument("--name", default=DEFAULT_NAME)
    create.add_argument("--public-key-file", type=Path, help="SSH public key (.pub)")
    create.add_argument("--wait", action="store_true", help="wait until the pod runs and print SSH details")
    sub.add_parser("list", help="list pods")
    get = sub.add_parser("get", help="show one pod with its SSH/SCP host and port")
    get.add_argument("pod_id")
    terminate = sub.add_parser("terminate", help="terminate and delete a pod and its volume")
    terminate.add_argument("pod_id")
    terminate.add_argument("--yes", action="store_true", help="don't ask for confirmation")
    gpus = sub.add_parser("gpus", help="GPU catalog with prices and stock")
    gpus.add_argument("--cloud", choices=["COMMUNITY", "SECURE"], default=DEFAULT_CLOUD)
    return p.parse_args(argv)


def main(argv: list[str] | None = None, *, transport: httpx.BaseTransport | None = None) -> int:
    """
    Runs one command.

    @param argv command-line arguments, or None for sys.argv
    @param transport replacement httpx transport, used by tests
    @return 0 on success, 1 on an API error, 2 on a missing key or aborted confirmation
    """
    args = parse_args(argv)
    api_key = read_api_key()
    if not api_key and not args.dry_run:
        print("RUNPOD_API_KEY is not set (environment or .env). Use --dry-run to see the request.", file=sys.stderr)
        return 2
    client = RunPodClient(api_key, dry_run=args.dry_run, transport=transport)
    try:
        if args.command == "create":
            public_key = read_public_key(args.public_key_file)
            if not public_key:
                print("warning: no SSH public key (PUBLIC_KEY or ~/.ssh/*.pub); the pod will have no SSH",
                      file=sys.stderr)
                if not args.dry_run:
                    return 2
            bodies = [
                build_create_body(gpu_id=resolve_gpu(g), public_key=public_key, name=args.name, cloud=args.cloud,
                                  image=args.image, container_disk_gb=args.disk, volume_gb=args.volume,
                                  gpu_count=args.gpu_count)
                for g in (args.gpu or DEFAULT_GPUS)
            ]
            pod = client.create_pod(bodies)
            if pod is None:
                fallbacks = [b["gpu"]["id"] for b in bodies[1:]]
                if fallbacks:
                    print(f"(on 400/403 the same body is retried with gpu.id = {fallbacks})")
                return 0
            print(f"created {pod['id']} ({pod.get('status')}); billed from now until terminated")
            if args.wait:
                pod = wait_until_running(client, pod["id"])
            print(describe_pod(pod))
        elif args.command == "list":
            pods = client.list_pods()
            for pod in pods:
                print(describe_pod(pod))
            if not args.dry_run:
                print(f"{len(pods)} pod(s)")
        elif args.command == "get":
            pod = client.get_pod(args.pod_id)
            if pod is not None:
                print(describe_pod(pod))
        elif args.command == "terminate":
            if not (args.yes or args.dry_run):
                typed = input(f"Terminate {args.pod_id} and delete its /workspace volume? Type the pod id: ")
                if typed.strip() != args.pod_id:
                    print("aborted", file=sys.stderr)
                    return 2
            client.terminate_pod(args.pod_id)
            if not args.dry_run:
                print(f"terminated {args.pod_id}")
        elif args.command == "gpus":
            for gpu in client.gpu_catalog(args.cloud):
                price = gpu.get("price", {})
                print(f"{gpu['id']:<32} {gpu.get('memory')} GB  community ${price.get('community')}/h  "
                      f"secure ${price.get('secure')}/h  stock {gpu.get('availability', '?')}")
    except RunPodError as e:
        print(f"RunPod API error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
