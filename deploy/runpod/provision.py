"""
Puts the locked models into the pod's Ollama and proves they are the tested ones. start.sh runs it
after Ollama is up and before the gateway opens.

For each selected model in models.lock.json:

1. If Ollama already has it with the locked digest (a restart with the /workspace cache), keep it.
2. Public models (source "ollama"): `ollama pull`, then compare the digest.
3. Private models (source "hf"): download the files listed in the lock from the private Hugging
   Face repo (QGEN_HF_MODEL_REPO, read with HF_TOKEN), check each file's sha256, then
   `ollama create <name> -f Modelfile` in that folder. The Modelfile's FROM lines name the GGUF
   next to it, so the created manifest (and so the digest) matches the one created on the host
   machine.
4. Compare the Ollama digest with the lock.
5. Warm up the models marked "warm" (one empty request each), so the first real request does not
   pay the load time.

A sha256 mismatch deletes the file and stops. A digest mismatch stops unless
QGEN_ALLOW_DIGEST_MISMATCH=1; then the gateway still opens and the host's status shows the mismatch
(an embedder mismatch turns dense search off there). The summary goes to stdout and, as JSON, to
--report.

    python3 provision.py --lock models.lock.json --models-dir /workspace/models

Settings (environment): HF_TOKEN, QGEN_HF_MODEL_REPO, QGEN_HF_REVISION (default "main"),
QGEN_MODELS (comma-separated names or aliases, or "all"; default: the required models),
QGEN_ALLOW_DIGEST_MISMATCH. Secrets are never printed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

OLLAMA_URL = "http://127.0.0.1:11434"
HASH_CHUNK = 8 * 1024 * 1024
WARM_KEEP_ALIVE = "30m"
"""Same keep_alive qgen's clients send, so warmed models stay loaded until the first job."""


class ProvisionError(RuntimeError):
    """A model could not be put in place, or is not the locked one."""


def normalize_name(name: str) -> str:
    """
    @param name an Ollama model name
    @return the name with ":latest" added when it has no tag
    """
    last = name.rsplit("/", 1)[-1]
    return name if ":" in last else f"{name}:latest"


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


def select_models(lock: dict[str, Any], wanted: str | None) -> list[dict[str, Any]]:
    """
    @param lock the parsed lock
    @param wanted QGEN_MODELS: comma-separated names or aliases, "all", or None/"" for the
           required models
    @return the lock entries to provision, in lock order
    @throws ProvisionError if a wanted name is not in the lock
    """
    models = lock.get("models") or []
    if not wanted or not wanted.strip():
        return [m for m in models if m.get("required", True)]
    if wanted.strip().lower() == "all":
        return list(models)
    chosen = []
    for item in (w.strip() for w in wanted.split(",") if w.strip()):
        match = [m for m in models if normalize_name(item) == normalize_name(m["name"])
                 or item in (m.get("aliases") or [])]
        if not match:
            raise ProvisionError(f"{item} is not in models.lock.json")
        if match[0] not in chosen:
            chosen.append(match[0])
    return [m for m in models if m in chosen]


class Ollama:
    """
    The pod's Ollama over HTTP (standard library only) plus its CLI for create.

    @param base_url where it listens
    @param binary the ollama executable
    """

    def __init__(self, base_url: str = OLLAMA_URL, binary: str = "ollama"):
        """
        @param base_url the local Ollama server
        @param binary the ollama executable used for `ollama create`
        """
        self.base_url = base_url.rstrip("/")
        self.binary = binary

    def _call(self, method: str, path: str, body: dict | None = None, timeout: float = 60.0) -> Any:
        """
        @param method HTTP method
        @param path API path, e.g. /api/tags
        @param body JSON body, or None
        @param timeout seconds to wait
        @return the decoded reply ({} for an empty one)
        @throws urllib.error.URLError when Ollama cannot be reached or answers with an error
        """
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(self.base_url + path, data=data, method=method,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            text = resp.read().decode("utf-8")
        return json.loads(text) if text.strip() else {}

    def digests(self) -> dict[str, str]:
        """
        @return model name -> digest, for every model Ollama has
        """
        tags = self._call("GET", "/api/tags")
        return {normalize_name(m["name"]): m["digest"] for m in tags.get("models") or []}

    def version(self) -> str:
        """
        @return Ollama's version string
        """
        return self._call("GET", "/api/version").get("version", "")

    def pull(self, name: str, log: Callable[[str], None]) -> None:
        """
        Pulls a public model, reporting progress about every 10 %.

        @param name the model
        @param log progress printer
        @throws ProvisionError if Ollama reports an error
        """
        data = json.dumps({"model": name, "stream": True}).encode("utf-8")
        req = urllib.request.Request(self.base_url + "/api/pull", data=data, method="POST",
                                     headers={"Content-Type": "application/json"})
        last_tenth = -1
        with urllib.request.urlopen(req, timeout=3600) as resp:
            for raw in resp:
                if not raw.strip():
                    continue
                part = json.loads(raw)
                if part.get("error"):
                    raise ProvisionError(f"pull {name}: {part['error']}")
                total, done = part.get("total"), part.get("completed")
                if total and done is not None:
                    tenth = int(10 * done / total)
                    if tenth != last_tenth:
                        last_tenth = tenth
                        log(f"  pull {name}: {10 * tenth}% of {total / 1e9:.2f} GB")

    def create(self, name: str, folder: Path) -> None:
        """
        Runs `ollama create <name> -f Modelfile` inside folder, so relative FROM lines resolve.

        @param name the model
        @param folder the folder with the Modelfile and its GGUF files
        @throws ProvisionError if the command fails
        """
        result = subprocess.run([self.binary, "create", name, "-f", "Modelfile"], cwd=folder,
                                capture_output=True, text=True, encoding="utf-8",
                                errors="replace", env={**os.environ, "OLLAMA_HOST": self.base_url})
        if result.returncode != 0:
            raise ProvisionError(f"ollama create {name} failed: {result.stderr.strip()[-500:]}")

    def warm(self, entry: dict[str, Any]) -> float:
        """
        Loads a model with one empty request.

        @param entry the model's lock entry
        @return seconds it took
        """
        started = time.monotonic()
        if "embedder" in (entry.get("roles") or []):
            self._call("POST", "/api/embed", {"model": entry["name"], "input": ["warm-up"],
                                               "keep_alive": WARM_KEEP_ALIVE}, timeout=600)
        else:
            self._call("POST", "/api/generate", {"model": entry["name"], "prompt": "",
                                                  "keep_alive": WARM_KEEP_ALIVE, "stream": False},
                       timeout=600)
        return time.monotonic() - started


@dataclass
class Outcome:
    """
    What happened to one model.

    @param name the model
    @param action "cached", "pulled", "created" or "failed"
    @param expected the locked digest
    @param actual the digest Ollama reports afterwards, or None
    @param note extra detail
    @param seconds how long the model took
    """

    name: str
    action: str
    expected: str
    actual: str | None = None
    note: str = ""
    seconds: float = 0.0

    @property
    def matches(self) -> bool:
        """Whether the digest equals the lock."""
        return self.actual is not None and self.actual == self.expected


Downloader = Callable[[str, str], Path]
"""(repo-relative file path, local folder) -> local file; see hf_downloader."""


def hf_downloader(repo: str, token: str | None, revision: str, local_dir: Path) -> Downloader:
    """
    Builds the downloader for the private repo. huggingface_hub resumes partial downloads and
    keeps finished ones, so a restarted pod does not fetch a file twice.

    @param repo the private model repo id (QGEN_HF_MODEL_REPO)
    @param token HF_TOKEN (read access is enough)
    @param revision branch, tag or commit
    @param local_dir where files land (repo paths are kept below it)
    @return the downloader
    """
    from huggingface_hub import hf_hub_download

    def download(repo_path: str, _folder: str) -> Path:
        """
        @param repo_path file path inside the model repo
        @param _folder unused (local_dir is fixed)
        @return the downloaded file's local path
        """
        return Path(hf_hub_download(repo_id=repo, filename=repo_path, revision=revision,
                                    token=token, local_dir=local_dir))

    return download


def fetch_private(entry: dict[str, Any], models_dir: Path, download: Downloader,
                  log: Callable[[str], None]) -> Path:
    """
    Downloads a private model's files and checks their sha256 against the lock.

    @param entry the model's lock entry (source kind "hf")
    @param models_dir local root mirroring the repo's paths
    @param download the downloader
    @param log progress printer
    @return the local folder holding the Modelfile and GGUF files
    @throws ProvisionError when a file's sha256 differs from the lock (the file is deleted)
    """
    source = entry["source"]
    folder = models_dir / source["path"]
    for item in source["files"]:
        repo_path = f"{source['path']}/{item['name']}"
        local = folder / item["name"]
        if not (local.is_file() and local.stat().st_size == item["size"]):
            log(f"  download {repo_path} ({item['size'] / 1e9:.2f} GB)")
            local = download(repo_path, source["path"])
        got = sha256_file(local)
        if got != item["sha256"]:
            local.unlink(missing_ok=True)
            raise ProvisionError(f"{repo_path}: sha256 {got[:12]} differs from the lock "
                                 f"{item['sha256'][:12]}; the file was deleted")
    return folder


def provision(entries: list[dict[str, Any]], ollama: Ollama, models_dir: Path,
              download: Downloader | None, log: Callable[[str], None] = print) -> list[Outcome]:
    """
    Provisions every entry; one failure does not stop the others.

    @param entries lock entries to provision
    @param ollama the pod's Ollama
    @param models_dir where private files are downloaded
    @param download downloader for private files, or None when no private repo is configured
    @param log progress printer
    @return one outcome per entry
    """
    outcomes = []
    for entry in entries:
        name, expected = normalize_name(entry["name"]), entry["digest"]
        started = time.monotonic()
        outcome = Outcome(name, "failed", expected)
        try:
            present = ollama.digests().get(name)
            if present == expected:
                outcome.action = "cached"
            elif entry["source"]["kind"] == "ollama":
                ollama.pull(entry["source"]["pull"], log)
                outcome.action = "pulled"
            elif entry["source"]["kind"] == "hf":
                if download is None:
                    raise ProvisionError(
                        "needs the private repo: set QGEN_HF_MODEL_REPO and HF_TOKEN")
                folder = fetch_private(entry, models_dir, download, log)
                ollama.create(name, folder)
                outcome.action = "created"
            else:
                raise ProvisionError(f"unknown source {entry['source']['kind']!r}")
            outcome.actual = ollama.digests().get(name)
            if not outcome.matches:
                outcome.note = "digest differs from models.lock.json"
        except (ProvisionError, OSError, urllib.error.URLError, ValueError) as e:
            outcome.note = str(e)
        outcome.seconds = time.monotonic() - started
        log(f"{name}: {outcome.action}, digest "
            f"{'matches' if outcome.matches else (outcome.actual or 'none')[:12]}"
            f"{' (' + outcome.note + ')' if outcome.note else ''}")
        outcomes.append(outcome)
    return outcomes


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """
    @param argv command-line arguments, or None for sys.argv
    @return the parsed arguments
    """
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description="Provision the locked models into Ollama.")
    p.add_argument("--lock", type=Path, default=here / "models.lock.json")
    p.add_argument("--models-dir", type=Path,
                   default=Path(os.environ.get("QGEN_MODELS_DIR", "/workspace/models")))
    p.add_argument("--ollama-url", default=OLLAMA_URL)
    p.add_argument("--report", type=Path, help="write the outcome as JSON here")
    p.add_argument("--no-warm", action="store_true", help="skip the warm-up requests")
    return p.parse_args(argv)


def main(argv: list[str] | None = None, *, download: Downloader | None = None,
         ollama: Ollama | None = None) -> int:
    """
    @param argv command-line arguments, or None for sys.argv
    @param download replacement downloader (tests)
    @param ollama replacement Ollama (tests)
    @return 0 when every selected model matches the lock (or mismatches are allowed), 1 otherwise
    """
    args = parse_args(argv)
    lock = json.loads(args.lock.read_text(encoding="utf-8"))
    ollama = ollama or Ollama(args.ollama_url, shutil.which("ollama") or "ollama")
    try:
        entries = select_models(lock, os.environ.get("QGEN_MODELS"))
    except ProvisionError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    version = ollama.version()
    if version != lock.get("ollama_version"):
        print(f"warning: Ollama {version} runs here, the lock was made with "
              f"{lock.get('ollama_version')}; digests of created models may differ",
              file=sys.stderr)
    if download is None and any(e["source"]["kind"] == "hf" for e in entries):
        repo = (os.environ.get("QGEN_HF_MODEL_REPO") or "").strip()
        if repo:
            download = hf_downloader(repo, os.environ.get("HF_TOKEN") or None,
                                     os.environ.get("QGEN_HF_REVISION") or "main", args.models_dir)
    outcomes = provision(entries, ollama, args.models_dir, download)
    allow = os.environ.get("QGEN_ALLOW_DIGEST_MISMATCH") == "1"
    failed = [o for o in outcomes if o.action == "failed"]
    mismatched = [o for o in outcomes if o.action != "failed" and not o.matches]
    warm: dict[str, float] = {}
    if not args.no_warm and not failed:
        skip = {o.name for o in mismatched}
        for entry in entries:
            if entry.get("warm") and normalize_name(entry["name"]) not in skip:
                try:
                    warm[entry["name"]] = round(ollama.warm(entry), 1)
                    print(f"warm {entry['name']}: {warm[entry['name']]} s")
                except (OSError, urllib.error.URLError, ValueError) as e:
                    print(f"warning: warm-up of {entry['name']} failed: {e}", file=sys.stderr)
    if args.report:
        args.report.write_text(json.dumps({
            "ollama_version": version, "lock_ollama_version": lock.get("ollama_version"),
            "models": [o.__dict__ for o in outcomes], "warm_seconds": warm}, indent=2),
            encoding="utf-8")
    if failed or (mismatched and not allow):
        print(f"provisioning failed: {len(failed)} failed, {len(mismatched)} digest mismatch(es)",
              file=sys.stderr)
        return 1
    print(f"provisioned {len(outcomes)} model(s)"
          + (f"; {len(mismatched)} digest mismatch(es) allowed" if mismatched else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
