"""
Uploads what an inference pod needs from the private Hugging Face model repo: the GGUF and
Modelfile of every locally created model in models.lock.json (source "hf"), the LoRA adapter it
came from (for the record, when given), and the pod scripts themselves.

    uv run --group training python deploy/runpod/push_models.py --dry-run
    uv run --group training python deploy/runpod/push_models.py
    uv run --group training python deploy/runpod/push_models.py --adapter qgen-typhoon-sft=<dir>

Repo layout (paths in the repo):

    deploy/start.sh, deploy/gateway.py, deploy/provision.py, deploy/models.lock.json
    models/<model>/<file>.gguf, models/<model>/Modelfile, models/<model>/adapter/...

Where the GGUF comes from: by default the local Ollama's own blob of the tested model (found through
/api/show, the same file the app ran), or a folder given with --source <model>=<folder> that holds
the file under the name in the lock. Either way its sha256 must equal the lock before anything is
sent.

Resuming: every file is compared with what the repo already holds and skipped when it is the
same: by sha256 for files the repo keeps in LFS (the pinned value from the lock, or the file hashed
here), by git blob id for small files kept in plain git. Each file above LARGE_FILE_BYTES goes
in its own commit, so a finished GGUF stays in the repo even if a later file fails, and
huggingface_hub's Xet storage sends only the chunks the server does not have yet. The changed
small files (Modelfile, pod scripts, adapter config) go together in one commit. A second run with
nothing changed uploads nothing and makes no commit.

Safety: the repo must exist and be private (creating it is a manual step, docs/deploy-runpod.md);
a public repo is refused. HF_TOKEN (write access) and QGEN_HF_MODEL_REPO are read from the
environment or the repository's .env and never printed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ENV_FILE = ROOT / ".env"
LOCK_PATH = HERE / "models.lock.json"

DEPLOY_FILES = ("start.sh", "gateway.py", "provision.py", "models.lock.json")
"""Pod scripts uploaded under deploy/ in the repo; the pod's bootstrap command fetches them."""

REPO_DEPLOY_DIR = "deploy"
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
HASH_CHUNK = 8 * 1024 * 1024
LARGE_FILE_BYTES = 10 * 1024 * 1024
"""Files above this size are uploaded one per commit; smaller changed files share one commit."""

_FROM_RE = re.compile(r"^FROM\s+(.+?)\s*$", re.MULTILINE)


@dataclass
class Upload:
    """
    One file to send.

    @param local the file on this machine
    @param repo_path its path in the repo
    @param size bytes
    @param sha256 the sha256 it must have (from the lock), or None when the lock does not pin it
    """

    local: Path
    repo_path: str
    size: int
    sha256: str | None = None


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


def sha256_file(path: Path) -> str:
    """
    @param path a file
    @return its sha256 (hex)
    """
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(HASH_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def git_blob_id(path: Path) -> str:
    """
    @param path a file
    @return its git blob id (sha1 of "blob <size>", a NUL byte and the content), the id the Hub
            reports for files kept in plain git
    """
    digest = hashlib.sha1(b"blob %d\0" % path.stat().st_size)  # noqa: S324 (git's own id)
    with path.open("rb") as f:
        while chunk := f.read(HASH_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def ollama_blob(name: str, sha256: str, ollama_url: str) -> Path | None:
    """
    Finds the local Ollama's blob for one locked file, through /api/show's FROM lines.

    @param name the model
    @param sha256 the file's locked sha256
    @param ollama_url the local Ollama
    @return the blob's path, or None when Ollama is not running or has no such blob
    """
    import httpx

    try:
        show = httpx.post(f"{ollama_url}/api/show", json={"model": name}, timeout=30.0)
    except httpx.HTTPError:
        return None
    if not show.is_success:
        return None
    for text in _FROM_RE.findall(show.json().get("modelfile", "")):
        path = Path(text.strip().strip('"'))
        if path.name == f"sha256-{sha256}" and path.is_file():
            return path
    return None


def parse_pairs(items: list[str] | None, flag: str) -> dict[str, Path]:
    """
    @param items "<model>=<folder>" strings
    @param flag the option name, for the error message
    @return model -> folder
    @throws SystemExit on a malformed item
    """
    pairs = {}
    for item in items or []:
        model, sep, folder = item.partition("=")
        if not sep or not model or not folder:
            raise SystemExit(f"{flag} takes <model>=<folder>, got {item!r}")
        pairs[model.strip()] = Path(folder.strip())
    return pairs


def _matches(model: str, entry: dict[str, Any]) -> bool:
    """
    @param model a name or alias given on the command line
    @param entry a lock entry
    @return whether they refer to the same model
    """
    full = model if ":" in model.rsplit("/", 1)[-1] else f"{model}:latest"
    return full == entry["name"] or model in (entry.get("aliases") or [])


def build_plan(lock: dict[str, Any], sources: dict[str, Path], adapters: dict[str, Path],
               ollama_url: str, only: list[str] | None = None) -> list[Upload]:
    """
    Lists every file to send, model files first.

    @param lock the parsed lock
    @param sources model -> folder holding its GGUF files (else the local Ollama blob is used)
    @param adapters model -> LoRA adapter folder to upload for the record
    @param ollama_url the local Ollama, for blob lookup
    @param only restrict to these models (names or aliases), or None for every private model
    @return the uploads
    @throws SystemExit when a file cannot be found
    """
    plan: list[Upload] = []
    for entry in lock.get("models") or []:
        source = entry.get("source") or {}
        if source.get("kind") != "hf" or (only and not any(_matches(m, entry) for m in only)):
            continue
        folder = next((p for m, p in sources.items() if _matches(m, entry)), None)
        for item in source["files"]:
            repo_path = f"{source['path']}/{item['name']}"
            if item["name"] == "Modelfile":
                local = HERE / source["modelfile"]
            elif folder is not None:
                local = folder / item["name"]
            else:
                local = ollama_blob(entry["name"], item["sha256"], ollama_url)
                if local is None:
                    hint = (entry.get("aliases") or [entry["name"]])[0]
                    raise SystemExit(f"{entry['name']}: no local Ollama blob for {item['name']}; "
                                     f"pass --source {hint}=<folder>")
            if not local.is_file():
                raise SystemExit(f"{repo_path}: source file not found")
            plan.append(Upload(local, repo_path, local.stat().st_size, item["sha256"]))
        adapter = next((p for m, p in adapters.items() if _matches(m, entry)), None)
        if adapter is not None:
            if not adapter.is_dir():
                raise SystemExit(f"{entry['name']}: adapter folder not found")
            files = (p for p in adapter.rglob("*") if p.is_file() and not p.name.startswith("."))
            for file in sorted(files):
                rel = file.relative_to(adapter).as_posix()
                plan.append(Upload(file, f"{source['path']}/adapter/{rel}", file.stat().st_size))
    for name in DEPLOY_FILES:
        local = HERE / name
        plan.append(Upload(local, f"{REPO_DEPLOY_DIR}/{name}", local.stat().st_size))
    return plan


def verify_hashes(plan: list[Upload], log=print) -> list[str]:
    """
    Hashes every file the lock pins.

    @param plan the uploads
    @param log progress printer
    @return one message per mismatch (empty when all match)
    """
    problems = []
    for item in plan:
        if item.sha256 is None:
            continue
        log(f"  hashing {item.repo_path} ({item.size / 1e9:.2f} GB)")
        got = sha256_file(item.local)
        if got != item.sha256:
            problems.append(f"{item.repo_path}: sha256 {got[:12]} differs from the lock "
                            f"{item.sha256[:12]}")
    return problems


@dataclass(frozen=True)
class Stored:
    """
    What the repo holds at one path.

    @param lfs_sha256 sha256 of the content when the repo keeps it in LFS, else None
    @param blob_id git blob id when the file is kept in plain git, else None
    """

    lfs_sha256: str | None
    blob_id: str | None


def remote_files(api: Any, repo: str, paths: list[str]) -> dict[str, Stored]:
    """
    @param api a huggingface_hub HfApi
    @param repo the repo id
    @param paths repo paths to look up
    @return path -> what the repo holds there (missing paths are absent)
    """
    found: dict[str, Stored] = {}
    for info in api.get_paths_info(repo, paths, repo_type="model", expand=False):
        lfs = getattr(info, "lfs", None)
        lfs_sha = getattr(lfs, "sha256", None) if lfs else None
        found[info.path] = Stored(lfs_sha, None if lfs_sha else getattr(info, "blob_id", None))
    return found


def already_stored(item: Upload, stored: Stored | None, local_sha256: str) -> bool:
    """
    @param item a planned upload
    @param stored what the repo holds at its path, or None
    @param local_sha256 the local file's sha256
    @return whether the repo already holds exactly this content
    """
    if stored is None:
        return False
    if stored.lfs_sha256:
        return stored.lfs_sha256 == local_sha256
    return stored.blob_id is not None and stored.blob_id == git_blob_id(item.local)


def push(plan: list[Upload], repo: str, token: str, log=print) -> int:
    """
    Uploads the files of the plan that the repo does not already hold: each large file in its own
    commit, the small ones together in one commit. Afterwards every file of the plan is checked
    against the repo again.

    @param plan the uploads (pinned files were already checked against the lock)
    @param repo the private repo id
    @param token a write token
    @param log progress printer
    @return number of files uploaded
    @throws SystemExit when the repo is missing or public, or reports different content after the
            upload
    """
    from huggingface_hub import CommitOperationAdd, HfApi
    from huggingface_hub.errors import RepositoryNotFoundError

    api = HfApi(token=token)
    try:
        info = api.repo_info(repo, repo_type="model")
    except RepositoryNotFoundError:
        raise SystemExit("the repo in QGEN_HF_MODEL_REPO does not exist or the token cannot "
                         "see it; create it as a private model repo first") from None
    if not getattr(info, "private", False):
        raise SystemExit("the repo in QGEN_HF_MODEL_REPO is public; refusing to upload model "
                         "weights")
    paths = [u.repo_path for u in plan]
    stored = remote_files(api, repo, paths)
    local_sha = {u.repo_path: u.sha256 or sha256_file(u.local) for u in plan}
    large, small = [], []
    for item in plan:
        if already_stored(item, stored.get(item.repo_path), local_sha[item.repo_path]):
            log(f"  skip {item.repo_path}: already in the repo")
        else:
            (large if item.size > LARGE_FILE_BYTES else small).append(item)
    for item in large:
        log(f"  upload {item.repo_path} ({item.size / 1e6:.1f} MB)")
        api.upload_file(path_or_fileobj=str(item.local), path_in_repo=item.repo_path, repo_id=repo,
                        repo_type="model", commit_message=f"Upload {item.repo_path}")
    if small:
        for item in small:
            log(f"  upload {item.repo_path} ({item.size / 1e3:.1f} kB)")
        operations = [CommitOperationAdd(path_in_repo=u.repo_path, path_or_fileobj=str(u.local))
                      for u in small]
        api.create_commit(repo_id=repo, repo_type="model", operations=operations,
                          commit_message=f"Upload {len(small)} small file(s)")
    if large or small:
        after = remote_files(api, repo, paths)
        for item in plan:
            if not already_stored(item, after.get(item.repo_path), local_sha[item.repo_path]):
                raise SystemExit(f"{item.repo_path}: the repo reports different content "
                                 "after upload")
        log(f"  verified {len(plan)} file(s) in the repo")
    return len(large) + len(small)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """
    @param argv command-line arguments, or None for sys.argv
    @return the parsed arguments
    """
    p = argparse.ArgumentParser(
        description="Upload private models and pod scripts to the private HF repo.")
    p.add_argument("--dry-run", action="store_true", help="list and hash the files, send nothing")
    p.add_argument("--model", action="append", help="only this model (name or alias); repeatable")
    p.add_argument("--source", action="append", metavar="MODEL=FOLDER",
                   help="folder holding the model's GGUF (default: the local Ollama's blob)")
    p.add_argument("--adapter", action="append", metavar="MODEL=FOLDER",
                   help="LoRA adapter folder to upload under models/<model>/adapter/")
    p.add_argument("--skip-hash", action="store_true", help="dry run only: do not hash")
    p.add_argument("--lock", type=Path, default=LOCK_PATH)
    p.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """
    @param argv command-line arguments, or None for sys.argv
    @return 0 on success, 1 on a hash mismatch or failed upload, 2 on missing settings
    """
    args = parse_args(argv)
    lock = json.loads(args.lock.read_text(encoding="utf-8"))
    try:
        plan = build_plan(lock, parse_pairs(args.source, "--source"),
                          parse_pairs(args.adapter, "--adapter"), args.ollama_url, args.model)
    except SystemExit as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    repo, token = read_setting("QGEN_HF_MODEL_REPO"), read_setting("HF_TOKEN")
    print(f"QGEN_HF_MODEL_REPO: {'set' if repo else 'not set'}; "
          f"HF_TOKEN: {'set' if token else 'not set'}")
    total = sum(u.size for u in plan)
    print(f"{len(plan)} file(s), {total / 1e9:.2f} GB:")
    for item in plan:
        pin = f"sha256 {item.sha256[:12]}" if item.sha256 else "not pinned"
        print(f"  {item.repo_path:<60} {item.size / 1e6:>10.1f} MB  {pin}")
    if not (args.dry_run and args.skip_hash):
        problems = verify_hashes(plan)
        if problems:
            print("\n".join(problems), file=sys.stderr)
            return 1
        print("every pinned file matches models.lock.json")
    if args.dry_run:
        print("dry run: nothing uploaded")
        return 0
    if not repo or not token:
        print("set QGEN_HF_MODEL_REPO and HF_TOKEN (environment or .env) first", file=sys.stderr)
        return 2
    try:
        sent = push(plan, repo, token)
    except SystemExit as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except Exception as e:  # noqa: BLE001 (network or API errors from huggingface_hub)
        print(f"upload failed ({type(e).__name__}); run the same command again to resume: "
              f"{str(e).replace(token, '<redacted>')}", file=sys.stderr)
        return 1
    print(f"done: {sent} file(s) uploaded")
    return 0


if __name__ == "__main__":
    sys.exit(main())
