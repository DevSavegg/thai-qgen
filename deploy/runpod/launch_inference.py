"""
Creates, starts, stops, deletes and checks the inference pod (RunPod REST API v2), reusing the
training kit's client (training/runpod/launch.py). Runbook: docs/deploy-runpod.md.

    # once: write QGEN_OLLAMA_TOKEN into .env
    uv run python deploy/runpod/launch_inference.py token
    # prices and stock; then the request with secrets hidden, sending nothing
    uv run python deploy/runpod/launch_inference.py gpus
    uv run python deploy/runpod/launch_inference.py --dry-run create
    uv run python deploy/runpod/launch_inference.py create --max-hours 3 --wait
    # pod, gateway and model digests
    uv run python deploy/runpod/launch_inference.py status <pod-id>
    # stop ends GPU billing; delete asks you to type the id
    uv run python deploy/runpod/launch_inference.py stop <pod-id>
    uv run python deploy/runpod/launch_inference.py start <pod-id>
    uv run python deploy/runpod/launch_inference.py delete <pod-id>

What the pod runs: the image's command is replaced by BOOTSTRAP, which downloads start.sh,
gateway.py, provision.py and models.lock.json from deploy/ in the private model repo (push_models.py
puts them there) and runs start.sh: pinned Ollama on 127.0.0.1, the locked models, warm-up, then
the gateway on GATEWAY_PORT, exposed as https://<pod-id>-<port>.proxy.runpod.net.

Secrets: RUNPOD_API_KEY, QGEN_OLLAMA_TOKEN (sent to the pod as QGEN_GATEWAY_TOKEN) and
QGEN_HF_READ_TOKEN (sent to the pod as HF_TOKEN) come from the environment or the repository's
.env and are never printed; --dry-run shows them as <...: not shown>. Pods get a read-only Hugging
Face token: the write token in HF_TOKEN stays on this machine for push_models.py.

Cost guard: --max-hours (default DEFAULT_MAX_HOURS) makes the pod stop itself after that long,
from inside (start.sh), so a forgotten pod stops billing for its GPU. A stopped pod still bills
for its /workspace volume until it is deleted.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import secrets
import sys
import time
from pathlib import Path
from types import ModuleType
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ENV_FILE = ROOT / ".env"
TRAINING_LAUNCH = ROOT / "training" / "runpod" / "launch.py"
"""The training kit's RunPod client, loaded by path (training/ is not a package)."""

GATEWAY_PORT = 8080
"""Port gateway.py listens on inside the pod, exposed as <port>/http."""

DEFAULT_NAME = "qgen-inference"

DEFAULT_GPUS = ["a40", "4090", "l4", "a5000", "3090"]
"""
GPU types tried in order until one has capacity (--gpu overrides). The four models used by default
hold 9.4 GB of weights (Typhoon 2.5 4B Q4 as generator and checker, the fine-tuned 4B Q4, BGE-M3
F16, Typhoon OCR 3B); all five required models, with the Qwen3 4B baseline, hold 11.9 GB (sizes
from models.lock.json). With their context caches an estimated 14 GB is in use when the default
four are loaded at once, so 24 GB is the floor. Catalog prices are in docs/deploy-runpod.md; `gpus`
prints the current figures, and `create` prints them again before it creates anything.
"""

GPU_ALIASES_EXTRA = {
    "a40": "NVIDIA A40",
    "a5000": "NVIDIA RTX A5000",
    "a4500": "NVIDIA RTX A4500",
    "a4000": "NVIDIA RTX A4000",
    "l4": "NVIDIA L4",
    "3090": "NVIDIA GeForce RTX 3090",
}
"""Inference-sized cards, added to the training kit's GPU_ALIASES."""

DEFAULT_CLOUD = "SECURE"
"""SECURE (data-center hosts) for predictable availability; COMMUNITY is cheaper but less
predictable."""

DEFAULT_CONTAINER_DISK_GB = 20
DEFAULT_VOLUME_GB = 50
"""/workspace: Ollama store about 15 GB, downloaded private files 2.5 GB, venv and logs; kept across
stop and start, so a restarted pod does not download again."""

DEFAULT_MAX_HOURS = 3.0
WAIT_TIMEOUT_S = 1800
"""--wait gives up after this long: image pull, Ollama install, model downloads and warm-up."""
WAIT_POLL_S = 15

SECRET_ENV = ("QGEN_GATEWAY_TOKEN", "HF_TOKEN", "PUBLIC_KEY", "QGEN_HF_MODEL_REPO")
"""Pod variables that are never printed (the repo id is private, though not a secret)."""

BOOTSTRAP = r"""set -euo pipefail
mkdir -p /opt/qgen && cd /opt/qgen
if [ -n "${PUBLIC_KEY:-}" ] && [ -x /start.sh ]; then
  (/start.sh >/var/log/runpod-start.log 2>&1 &)
fi
for f in start.sh gateway.py provision.py models.lock.json; do
  curl -fsSL --retry 5 --retry-delay 3 -H "Authorization: Bearer $HF_TOKEN" -o "$f" \
    "https://huggingface.co/$QGEN_HF_MODEL_REPO/resolve/${QGEN_HF_REVISION:-main}/deploy/$f"
done
exec bash start.sh
"""
"""
The pod's command. It fetches the pod scripts from the private repo (curl drops the Authorization
header on the redirect to the file CDN) and hands over to start.sh. With --ssh the image's own
/start.sh also runs, for sshd.
"""


def load_training_launch(path: Path = TRAINING_LAUNCH) -> ModuleType:
    """
    @param path the training kit's launch.py
    @return it, loaded as a module
    @throws FileNotFoundError if it is missing
    """
    if not path.is_file():
        raise FileNotFoundError(f"{path.relative_to(ROOT).as_posix()} is missing")
    spec = importlib.util.spec_from_file_location("qgen_training_launch", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def read_setting(name: str, env: dict[str, str] | None = None,
                 dotenv: Path = ENV_FILE) -> str | None:
    """
    Reads one setting from the environment, then from .env, without printing it.

    @param name the variable
    @param env environment (default os.environ)
    @param dotenv the .env file
    @return the value, or None
    """
    env = os.environ if env is None else env
    if (env.get(name) or "").strip():
        return env[name].strip()
    if dotenv.is_file():
        for line in dotenv.read_text(encoding="utf-8").splitlines():
            key, sep, value = line.strip().partition("=")
            if sep and key.strip().removeprefix("export ").strip() == name:
                return value.strip().strip('"').strip("'") or None
    return None


def write_token(dotenv: Path = ENV_FILE, *, rotate: bool = False) -> str:
    """
    Puts a new random QGEN_OLLAMA_TOKEN into .env (git-ignored) without printing it.

    @param dotenv the .env file
    @param rotate replace an existing token
    @return "kept" when a token exists and rotate is false, else "written"
    """
    lines = dotenv.read_text(encoding="utf-8").splitlines() if dotenv.is_file() else []
    has = [i for i, line in enumerate(lines)
           if line.strip().partition("=")[0].strip() == "QGEN_OLLAMA_TOKEN"]
    if has and not rotate:
        return "kept"
    entry = f"QGEN_OLLAMA_TOKEN={secrets.token_urlsafe(32)}"
    if has:
        lines[has[0]] = entry
        lines = [line for i, line in enumerate(lines) if i not in has[1:]]
    else:
        lines.append(entry)
    dotenv.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return "written"


def proxy_url(pod_id: str, port: int = GATEWAY_PORT) -> str:
    """
    @param pod_id the pod id
    @param port the gateway port
    @return the pod's public HTTPS URL for that port
    """
    return f"https://{pod_id}-{port}.proxy.runpod.net"


def build_inference_body(*, gpu_id: str, gateway_token: str, hf_token: str, hf_repo: str,
                         hf_revision: str = "main", name: str = DEFAULT_NAME,
                         cloud: str = DEFAULT_CLOUD, image: str,
                         max_hours: float = DEFAULT_MAX_HOURS,
                         container_disk_gb: int = DEFAULT_CONTAINER_DISK_GB,
                         volume_gb: int = DEFAULT_VOLUME_GB, port: int = GATEWAY_PORT,
                         models: str | None = None, public_key: str | None = None,
                         min_cuda: str = "12.8") -> dict[str, Any]:
    """
    Builds the POST /v2/pods body for the inference pod.

    @param gpu_id RunPod GPU type id
    @param gateway_token the token the gateway requires (QGEN_OLLAMA_TOKEN on this machine)
    @param hf_token a read token for the private repo
    @param hf_repo the private repo id
    @param hf_revision branch, tag or commit to download from
    @param name pod name
    @param cloud "SECURE" or "COMMUNITY"
    @param image container image (needs bash, curl and python3)
    @param max_hours self-stop after this many hours; 0 disables
    @param container_disk_gb ephemeral disk
    @param volume_gb persistent /workspace disk
    @param port gateway port
    @param models QGEN_MODELS for the pod, or None for the required models
    @param public_key SSH public key to also start sshd (exposes 22/tcp), or None
    @param min_cuda lowest CUDA version the host driver must support
    @return the request body
    """
    env = {
        "QGEN_GATEWAY_TOKEN": gateway_token,
        "QGEN_GATEWAY_PORT": str(port),
        "HF_TOKEN": hf_token,
        "QGEN_HF_MODEL_REPO": hf_repo,
        "QGEN_HF_REVISION": hf_revision,
        "QGEN_MAX_HOURS": f"{max_hours:g}",
        "HF_HOME": "/workspace/hf-cache",
        "OLLAMA_MODELS": "/workspace/ollama",
        "PYTHONUNBUFFERED": "1",
    }
    if models:
        env["QGEN_MODELS"] = models
    ports = [f"{port}/http"]
    if public_key:
        env["PUBLIC_KEY"] = public_key
        ports.append("22/tcp")
    return {
        "name": name,
        "image": image,
        "cloud": cloud,
        "gpu": {"id": gpu_id, "count": 1, "minCudaVersion": min_cuda},
        "disk": container_disk_gb,
        "mounts": {"persistent": {"size": volume_gb, "path": "/workspace"}},
        "ports": ports,
        "env": env,
        "cmd": ["bash", "-c", BOOTSTRAP],
    }


def redact_body(body: Any) -> Any:
    """
    @param body a request body
    @return a copy with every SECRET_ENV value replaced, safe to print
    """
    if not isinstance(body, dict):
        return body
    safe = json.loads(json.dumps(body))
    env = safe.get("env") or {}
    for key in SECRET_ENV:
        if env.get(key):
            env[key] = f"<{key}: not shown>"
    return safe


def make_client(launch: ModuleType, api_key: str | None, *, dry_run: bool, transport=None,
                secrets_to_hide: tuple[str | None, ...] = ()):
    """
    Builds the training kit's RunPodClient with secret-safe dry-run printing and pod actions.

    @param launch the training kit's module
    @param api_key RunPod API key, or None in dry-run mode
    @param dry_run print requests instead of sending them
    @param transport replacement httpx transport (tests)
    @param secrets_to_hide values removed from any error text
    @return the client
    """

    class InferenceClient(launch.RunPodClient):
        """RunPodClient plus start/stop, with redacted dry-run output."""

        def request(self, method: str, path: str, *, body: Any = None,
                    params: dict | None = None) -> Any:
            """
            RunPodClient.request with secrets removed from dry-run output and error text.

            @param method HTTP method
            @param path path under the API host
            @param body JSON body or None
            @param params query parameters or None
            @return the decoded reply, or None in dry-run mode
            @throws RunPodError (redacted) when the API rejects the request
            """
            if self.dry_run:
                query = ("?" + "&".join(f"{k}={v}" for k, v in params.items())) if params else ""
                print(f"DRY RUN: {method} {self.base_url}{path}{query}")
                print("Authorization: Bearer <RUNPOD_API_KEY, not shown>")
                if body is not None:
                    print(json.dumps(redact_body(body), indent=2))
                return None
            try:
                return super().request(method, path, body=body, params=params)
            except launch.RunPodError as e:
                text = str(e)
                for secret in secrets_to_hide:
                    if secret:
                        text = text.replace(secret, "<redacted>")
                raise launch.RunPodError(text) from None

        def pod_action(self, pod_id: str, action: str) -> Any:
            """
            @param pod_id the pod
            @param action "start", "stop" or "restart"
            @return the API's reply
            """
            return self.request("POST", f"/v2/pods/{pod_id}/action", body={"action": action})

    return InferenceClient(api_key, dry_run=dry_run, transport=transport)


def price_lines(catalog: list[dict], gpu_ids: list[str], cloud: str, max_hours: float) -> list[str]:
    """
    @param catalog the GPU catalog (GET /v2/catalog/gpus)
    @param gpu_ids the GPU types that will be tried, in order
    @param cloud "SECURE" or "COMMUNITY"
    @param max_hours the self-stop time
    @return one line per GPU type: price per hour, stock, and the cost at max_hours
    """
    by_id = {g.get("id"): g for g in catalog}
    lines = []
    for gpu_id in gpu_ids:
        gpu = by_id.get(gpu_id)
        if gpu is None:
            lines.append(f"  {gpu_id:<32} not in the {cloud} catalog")
            continue
        price = (gpu.get("price") or {}).get(cloud.lower())
        stock = gpu.get("availability", "?")
        cost = (f"; about ${price * max_hours:.2f} for {max_hours:g} h"
                if price and max_hours else "")
        lines.append(f"  {gpu_id:<32} {gpu.get('memory')} GB  ${price}/h  stock {stock}{cost}")
    return lines


def gateway_check(url: str, token: str | None, *, transport=None) -> list[str]:
    """
    Checks the gateway and the model digests with qgen.remote.

    @param url the pod's proxy URL
    @param token QGEN_OLLAMA_TOKEN
    @param transport replacement httpx transport (tests)
    @return report lines
    """
    from qgen import remote

    config = remote.RemoteConfig(url=url, token=token)
    remote.clear_health_cache()
    state = remote.status(config, transport=transport)
    if not state["reachable"]:
        return [f"  gateway: not reachable ({state['error']})"]
    lines = [f"  gateway: reachable, Ollama {state['version']}, "
             f"{state['round_trip_ms']} ms round trip"]
    for model in state["models"]:
        lines.append(f"  {model['state']:<9} {model['name']}")
    lines += [f"  warning: {w}" for w in state["warnings"]]
    return lines


def parse_args(argv: list[str] | None, aliases: dict[str, str] | None = None) -> argparse.Namespace:
    """
    @param argv command-line arguments, or None for sys.argv
    @param aliases GPU aliases for the help text
    @return the parsed arguments
    """
    p = argparse.ArgumentParser(description="Manage the inference pod (RunPod REST API v2).")
    p.add_argument("--dry-run", action="store_true", help="print requests, send nothing")
    sub = p.add_subparsers(dest="command", required=True)
    token = sub.add_parser("token", help="write a random QGEN_OLLAMA_TOKEN into .env (not printed)")
    token.add_argument("--rotate", action="store_true", help="replace an existing token")
    gpus = sub.add_parser("gpus", help="GPU catalog with prices and stock")
    gpus.add_argument("--cloud", choices=["COMMUNITY", "SECURE"], default=DEFAULT_CLOUD)
    create = sub.add_parser("create", help="create the inference pod (billed until stopped)")
    create.add_argument("--gpu", action="append",
                        help="GPU alias (a training-kit alias such as 4090 or a100, or "
                             f"{', '.join(sorted(aliases or GPU_ALIASES_EXTRA))}) or exact id; "
                             f"repeat to fall back (default {', '.join(DEFAULT_GPUS)})")
    create.add_argument("--cloud", choices=["COMMUNITY", "SECURE"], default=DEFAULT_CLOUD)
    create.add_argument("--max-hours", type=float, default=DEFAULT_MAX_HOURS,
                        help="the pod stops itself after this many hours "
                             f"(default {DEFAULT_MAX_HOURS:g}; 0 = never)")
    create.add_argument("--models", help="QGEN_MODELS for the pod: names or aliases, or 'all' "
                                         "(default: required)")
    create.add_argument("--revision", default="main",
                        help="branch, tag or commit of the private repo")
    create.add_argument("--image", help="container image (default: the training kit's)")
    create.add_argument("--disk", type=int, default=DEFAULT_CONTAINER_DISK_GB,
                        help="container disk, GB")
    create.add_argument("--volume", type=int, default=DEFAULT_VOLUME_GB,
                        help="/workspace volume, GB")
    create.add_argument("--name", default=DEFAULT_NAME)
    create.add_argument("--ssh", action="store_true",
                        help="also start sshd with your public key (22/tcp)")
    create.add_argument("--public-key-file", type=Path, help="SSH public key (.pub) for --ssh")
    create.add_argument("--wait", action="store_true", help="wait until the gateway answers")
    for command, text in (("status", "pod state, gateway health and model digests"),
                          ("start", "start a stopped pod"),
                          ("stop", "stop a pod (GPU billing ends)"),
                          ("delete", "delete a pod and its /workspace volume")):
        cmd = sub.add_parser(command, help=text)
        cmd.add_argument("pod_id")
        if command == "delete":
            cmd.add_argument("--yes", action="store_true", help="don't ask for confirmation")
    sub.add_parser("list", help="list pods")
    return p.parse_args(argv)


def wait_until_ready(client, pod_id: str, token: str | None, *, timeout_s: int = WAIT_TIMEOUT_S,
                     transport=None, sleep=time.sleep, clock=time.monotonic) -> bool:
    """
    Polls the pod until RUNNING, then the gateway until it answers with the token.

    @param client the RunPod client
    @param pod_id the pod
    @param token QGEN_OLLAMA_TOKEN
    @param timeout_s how long to wait
    @param transport replacement httpx transport for the gateway probe (tests)
    @param sleep waits between polls (tests)
    @param clock monotonic clock (tests)
    @return true when the gateway answered in time
    """
    from qgen import remote

    deadline = clock() + timeout_s
    binding = remote.Binding(proxy_url(pod_id), token=token, remote=True)
    while clock() < deadline:
        pod = client.get_pod(pod_id) or {}
        status = pod.get("status")
        if status in ("ERROR", "TERMINATED", "EXITED"):
            print(f"  {pod_id}: {status}", file=sys.stderr)
            return False
        if status == "RUNNING":
            result = remote.probe(binding, transport=transport)
            if result.reachable:
                return True
            print(f"  {pod_id}: running, gateway not ready yet ({result.error})", file=sys.stderr)
        else:
            print(f"  {pod_id}: {status}...", file=sys.stderr)
        sleep(WAIT_POLL_S)
    return False


def main(argv: list[str] | None = None, *, transport=None, gateway_transport=None,
         launch: ModuleType | None = None) -> int:
    """
    Runs one command.

    @param argv command-line arguments, or None for sys.argv
    @param transport replacement httpx transport for the RunPod API (tests)
    @param gateway_transport replacement httpx transport for the gateway (tests)
    @param launch replacement training kit module (tests)
    @return 0 on success, 1 on an API error or a pod that did not come up, 2 on missing settings
            or an aborted confirmation
    """
    args = parse_args(argv)
    if args.command == "token":
        result = write_token(rotate=args.rotate)
        print("QGEN_OLLAMA_TOKEN already in .env (use --rotate to replace it)" if result == "kept"
              else "wrote a new QGEN_OLLAMA_TOKEN to .env (not shown); this machine and the pod "
                   "use the same value")
        return 0
    launch = launch or load_training_launch()
    launch.GPU_ALIASES.update(GPU_ALIASES_EXTRA)
    api_key = read_setting("RUNPOD_API_KEY")
    if not api_key and not args.dry_run:
        print("RUNPOD_API_KEY is not set (environment or .env). Use --dry-run to see the "
              "request.", file=sys.stderr)
        return 2
    gateway_token = read_setting("QGEN_OLLAMA_TOKEN")
    hf_read = read_setting("QGEN_HF_READ_TOKEN")
    hf_repo = read_setting("QGEN_HF_MODEL_REPO")
    client = make_client(launch, api_key, dry_run=args.dry_run, transport=transport,
                         secrets_to_hide=(api_key, gateway_token, hf_read))
    try:
        if args.command == "gpus":
            for gpu in client.gpu_catalog(args.cloud):
                price = gpu.get("price", {})
                print(f"{gpu['id']:<32} {gpu.get('memory')} GB  "
                      f"community ${price.get('community')}/h  secure ${price.get('secure')}/h  "
                      f"stock {gpu.get('availability', '?')}")
        elif args.command == "create":
            return _create(args, client, launch, gateway_token, hf_read, hf_repo, gateway_transport)
        elif args.command == "list":
            for pod in client.list_pods():
                print(f"{pod.get('id')}  {pod.get('name')}  {pod.get('status')}  "
                      f"${pod.get('cost')}/h")
        elif args.command == "status":
            pod = client.get_pod(args.pod_id)
            if pod is not None:
                gpu = (pod.get("gpu") or {}).get("id", "?")
                print(f"{pod.get('id')}  {pod.get('name')}  {pod.get('status')}  {gpu}  "
                      f"${pod.get('cost')}/h")
                print(f"  QGEN_OLLAMA_URL={proxy_url(args.pod_id)}")
                if pod.get("status") == "RUNNING":
                    print("\n".join(gateway_check(proxy_url(args.pod_id), gateway_token,
                                                  transport=gateway_transport)))
        elif args.command in ("start", "stop"):
            client.pod_action(args.pod_id, args.command)
            if not args.dry_run:
                after = ("; the /workspace volume is still billed until the pod is deleted"
                         if args.command == "stop"
                         else "; run status to see when the gateway answers")
                print(f"{args.command} requested for {args.pod_id}{after}")
        elif args.command == "delete":
            if not (args.yes or args.dry_run):
                typed = input(f"Delete {args.pod_id} and its /workspace volume? Type the pod id: ")
                if typed.strip() != args.pod_id:
                    print("aborted", file=sys.stderr)
                    return 2
            client.terminate_pod(args.pod_id)
            if not args.dry_run:
                print(f"deleted {args.pod_id}")
    except launch.RunPodError as e:
        print(f"RunPod API error: {e}", file=sys.stderr)
        return 1
    return 0


def _create(args: argparse.Namespace, client, launch: ModuleType, gateway_token: str | None,
            hf_read: str | None, hf_repo: str | None, gateway_transport) -> int:
    """
    The create command: check settings, show prices, create, optionally wait.

    @param args parsed arguments
    @param client the RunPod client
    @param launch the training kit's module
    @param gateway_token QGEN_OLLAMA_TOKEN
    @param hf_read QGEN_HF_READ_TOKEN
    @param hf_repo QGEN_HF_MODEL_REPO
    @param gateway_transport replacement httpx transport for the gateway (tests)
    @return main's exit code
    """
    missing = [name for name, value in (("QGEN_OLLAMA_TOKEN", gateway_token),
                                        ("QGEN_HF_READ_TOKEN", hf_read),
                                        ("QGEN_HF_MODEL_REPO", hf_repo)) if not value]
    if missing and not args.dry_run:
        print(f"not set (environment or .env): {', '.join(missing)}; see docs/deploy-runpod.md",
              file=sys.stderr)
        return 2
    if args.max_hours <= 0:
        print("warning: --max-hours 0: the pod runs, and bills, until you stop it", file=sys.stderr)
    public_key = None
    if args.ssh:
        public_key = launch.read_public_key(args.public_key_file)
        if not public_key:
            print("--ssh needs a public key (PUBLIC_KEY or ~/.ssh/*.pub)", file=sys.stderr)
            return 2
    gpu_ids = [launch.resolve_gpu(g) for g in (args.gpu or DEFAULT_GPUS)]
    print(f"GPU prices ({args.cloud} cloud, from the RunPod catalog):")
    catalog = client.gpu_catalog(args.cloud)
    if catalog:
        print("\n".join(price_lines(catalog, gpu_ids, args.cloud, args.max_hours)))
    bodies = [build_inference_body(
        gpu_id=gpu_id, gateway_token=gateway_token or "", hf_token=hf_read or "",
        hf_repo=hf_repo or "<QGEN_HF_MODEL_REPO>", hf_revision=args.revision, name=args.name,
        cloud=args.cloud, image=args.image or launch.DEFAULT_IMAGE, max_hours=args.max_hours,
        container_disk_gb=args.disk, volume_gb=args.volume, models=args.models,
        public_key=public_key, min_cuda=launch.MIN_CUDA_VERSION) for gpu_id in gpu_ids]
    pod = client.create_pod(bodies)
    if pod is None:
        if len(bodies) > 1:
            others = [b["gpu"]["id"] for b in bodies[1:]]
            print(f"(on 400/403 the same body is retried with gpu.id = {others})")
        return 0
    pod_id = pod["id"]
    self_stop = f" (it stops itself after {args.max_hours:g} h)" if args.max_hours > 0 else ""
    print(f"created {pod_id} on {(pod.get('gpu') or {}).get('id', '?')} at ${pod.get('cost')}/h; "
          f"billed until stopped{self_stop}")
    print("Set on this machine (QGEN_OLLAMA_TOKEN is already in .env):")
    print(f"  QGEN_OLLAMA_URL={proxy_url(pod_id)}")
    print("  QGEN_OLLAMA_FALLBACK_URL=http://127.0.0.1:11434")
    if args.wait:
        if not wait_until_ready(client, pod_id, gateway_token, transport=gateway_transport):
            print("the gateway did not answer in time; the pod is still billed. Check the pod's "
                  f"logs, or stop it: launch_inference.py stop {pod_id}", file=sys.stderr)
            return 1
        print("\n".join(gateway_check(proxy_url(pod_id), gateway_token,
                                      transport=gateway_transport)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
