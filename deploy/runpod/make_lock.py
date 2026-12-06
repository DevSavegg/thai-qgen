"""
Writes deploy/runpod/models.lock.json from the local Ollama: the exact models the app was tested
with, so an inference pod can rebuild them and prove it did.

    uv run python deploy/runpod/make_lock.py             # write the lock
    uv run python deploy/runpod/make_lock.py --check     # exit 1 if the lock is out of date
    uv run python deploy/runpod/make_lock.py --offline   # skip the public-registry comparison

For every model the app uses (app_models(): the generator of each composer preset, the remaining
generator aliases, the checker, the embedder and the default OCR model) it records:

- the Ollama digest from /api/tags (sha256 of the model's manifest; equal digests mean equal
  weights, template and parameters);
- the sha256 and size of each GGUF blob that the model's `FROM` lines point to (/api/show), hashed
  from the file itself rather than trusted from its name;
- where a pod gets it. A model with a Modelfile in deploy/runpod/modelfiles/ was created locally
  (the fine-tuned generator): it comes from the private Hugging Face model repo, as the GGUF plus
  that Modelfile (push_models.py uploads both). Any other model comes from its public registry
  (`ollama pull`), and only if the registry's current manifest has the locked digest; without
  --offline this script fetches each public manifest (a few hundred bytes of metadata, no weights)
  and refuses a lock whose public models no longer match. The lock is the same with and without
  --offline; only the check differs.

Only metadata endpoints of the local Ollama are called (/api/version, /api/tags, /api/show); no
model is loaded. Blob paths are read but never written to the lock.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LOCK_PATH = HERE / "models.lock.json"
MODELFILES_DIR = HERE / "modelfiles"

LOCK_SCHEMA = 1
"""Version of the lock's layout; provision.py and qgen.remote read this one."""

HF_MODELS_DIR = "models"
"""Folder of the private Hugging Face repo that holds one sub-folder per private model."""

DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"

MANIFEST_ACCEPT = "application/vnd.docker.distribution.manifest.v2+json"
"""Media type Ollama registries serve manifests as; the digest is the sha256 of these bytes."""

HASH_CHUNK = 8 * 1024 * 1024

_FROM_RE = re.compile(r"^FROM\s+(.+?)\s*$", re.MULTILINE)


@dataclass(frozen=True)
class AppModel:
    """
    One model the app uses.

    @param name full Ollama name (aliases resolved)
    @param aliases short names qgen uses for it
    @param roles "generator", "checker", "embedder", "ocr"
    @param required whether the app's default paths need it on the pod
    @param warm whether the pod loads it before opening the gateway
    """

    name: str
    aliases: tuple[str, ...]
    roles: tuple[str, ...]
    required: bool
    warm: bool


def normalize_name(name: str) -> str:
    """
    @param name an Ollama model name
    @return the name with ":latest" added when it has no tag
    """
    last = name.rsplit("/", 1)[-1]
    return name if ":" in last else f"{name}:latest"


def app_models() -> list[AppModel]:
    """
    Collects the models from qgen's own settings, so the lock follows the code.

    @return the models, required ones first
    """
    from qgen.embed import EMBED_ALIASES
    from qgen.llm import MODEL_ALIASES
    from qgen.ocr import DEFAULT_OCR_MODEL, OCR_ALIASES
    from qgen_api.presets import DEFAULT_PRESET, EMBEDDER, PRESETS, VERIFIER

    entries: dict[str, dict[str, Any]] = {}

    def add(alias_or_name: str, table: dict[str, str], role: str, required: bool,
            warm: bool) -> None:
        """
        @param alias_or_name an app alias or a full Ollama name
        @param table the alias table the name comes from
        @param role the model's role (generator, checker, embedder, ocr)
        @param required whether a pod must provision it
        @param warm whether the pod loads it once at boot
        """
        name = normalize_name(table.get(alias_or_name, alias_or_name))
        entry = entries.setdefault(
            name, {"aliases": [], "roles": [], "required": False, "warm": False})
        is_alias = alias_or_name in table or normalize_name(alias_or_name) != alias_or_name
        if is_alias and alias_or_name not in entry["aliases"]:
            entry["aliases"].append(alias_or_name)
        if role not in entry["roles"]:
            entry["roles"].append(role)
        entry["required"] |= required
        entry["warm"] |= warm

    for preset in PRESETS:
        generator = normalize_name(MODEL_ALIASES.get(preset.generator, preset.generator))
        private = _modelfile_for(generator)
        add(preset.generator, MODEL_ALIASES, "generator", True,
            preset.key == DEFAULT_PRESET or private is not None)
    add(VERIFIER, MODEL_ALIASES, "checker", True, True)
    add(EMBEDDER, EMBED_ALIASES, "embedder", True, True)
    ocr_aliases = {alias: name for alias, name in OCR_ALIASES.items() if name == DEFAULT_OCR_MODEL}
    add(next(iter(ocr_aliases), DEFAULT_OCR_MODEL), ocr_aliases, "ocr", True, False)
    for alias in MODEL_ALIASES:
        add(alias, MODEL_ALIASES, "generator", False, False)
    models = [AppModel(name, tuple(e["aliases"]), tuple(e["roles"]), e["required"], e["warm"])
              for name, e in entries.items()]
    return sorted(models, key=lambda m: not m.required)


def _modelfile_for(name: str) -> Path | None:
    """
    @param name a normalized model name
    @return deploy/runpod/modelfiles/<model>.Modelfile (":latest" models) or
            <model>-<tag>.Modelfile, if it exists
    """
    base, _, tag = name.partition(":")
    stem = base.replace("/", "-") + ("" if tag == "latest" else f"-{tag}")
    path = MODELFILES_DIR / f"{stem}.Modelfile"
    return path if path.is_file() else None


def sha256_file(path: Path) -> tuple[str, int]:
    """
    @param path a file
    @return its sha256 (hex) and size in bytes
    """
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as f:
        while chunk := f.read(HASH_CHUNK):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def from_paths(modelfile: str) -> list[str]:
    """
    @param modelfile a Modelfile's text
    @return the argument of every FROM line, in order
    """
    return [m.group(1).strip().strip('"') for m in _FROM_RE.finditer(modelfile)]


def registry_manifest_url(name: str) -> str:
    """
    @param name a normalized model name
    @return the URL of its manifest in its public registry (registry.ollama.ai, or hf.co for
            hf.co/... names)
    """
    base, _, tag = name.rpartition(":")
    if base.startswith("hf.co/"):
        return f"https://hf.co/v2/{base.removeprefix('hf.co/')}/manifests/{tag}"
    path = base if "/" in base else f"library/{base}"
    return f"https://registry.ollama.ai/v2/{path}/manifests/{tag}"


def registry_digest(name: str, http: httpx.Client) -> str | None:
    """
    @param name a normalized model name
    @param http client for the public registry
    @return the sha256 of the registry's current manifest, or None if it has no such model
    @throws httpx.HTTPError when the registry cannot be reached
    """
    resp = http.get(registry_manifest_url(name), headers={"Accept": MANIFEST_ACCEPT},
                    follow_redirects=True)
    if resp.status_code == 404:
        return None
    resp.raise_for_status()
    return hashlib.sha256(resp.content).hexdigest()


def build_lock(models: list[AppModel], ollama: httpx.Client, registry: httpx.Client | None,
               log=print) -> dict[str, Any]:
    """
    @param models the models to lock
    @param ollama client for the local Ollama
    @param registry client for public registries, or None to skip the comparison
    @param log progress printer
    @return the lock
    @throws SystemExit-worthy RuntimeError when a model is missing locally, a blob does not hash
            to its name, or a public model's registry digest differs
    """
    version = ollama.get("/api/version").raise_for_status().json()["version"]
    listed = ollama.get("/api/tags").raise_for_status().json()["models"]
    tags = {normalize_name(m["name"]): m for m in listed}
    entries = []
    for model in models:
        tag = tags.get(model.name)
        if tag is None:
            raise RuntimeError(f"{model.name} is not in the local Ollama")
        show = ollama.post("/api/show", json={"model": model.name}).raise_for_status().json()
        blobs = []
        for path_text in from_paths(show.get("modelfile", "")):
            path = Path(path_text)
            if not path.is_file():
                raise RuntimeError(f"{model.name}: FROM blob not found")
            log(f"  hashing a {path.stat().st_size / 1e9:.2f} GB blob of {model.name}")
            sha, size = sha256_file(path)
            if path.name.startswith("sha256-") and path.name != f"sha256-{sha}":
                raise RuntimeError(f"{model.name}: blob content does not match its name")
            blobs.append({"sha256": sha, "size": size})
        details = show.get("details") or {}
        entry: dict[str, Any] = {
            "name": model.name,
            "aliases": list(model.aliases),
            "roles": list(model.roles),
            "required": model.required,
            "warm": model.warm,
            "digest": tag["digest"],
            "size": tag.get("size"),
            "details": {k: details.get(k)
                        for k in ("family", "parameter_size", "quantization_level")},
            "capabilities": show.get("capabilities") or [],
            "blobs": blobs,
        }
        modelfile = _modelfile_for(model.name)
        if modelfile is not None:
            entry["source"] = _private_source(model, modelfile, blobs)
        else:
            entry["source"] = {"kind": "ollama", "pull": model.name}
            if registry is not None:
                public = registry_digest(model.name, registry)
                if public != tag["digest"]:
                    raise RuntimeError(
                        f"{model.name}: the public registry no longer serves the tested build "
                        f"(registry {public}, local {tag['digest']}); add its Modelfile to "
                        "deploy/runpod/modelfiles/ and push it privately")
        entries.append(entry)
        log(f"{model.name}: {tag['digest'][:12]} ({entry['source']['kind']})")
    return {
        "schema": LOCK_SCHEMA,
        "ollama_version": version,
        "hf_models_dir": HF_MODELS_DIR,
        "models": entries,
    }


def _private_source(model: AppModel, modelfile: Path,
                    blobs: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Describes the files a pod downloads for a locally created model.

    @param model the model
    @param modelfile its Modelfile in the repository
    @param blobs the hashed FROM blobs of the local model
    @return the "source" entry: repo folder and the sha256 of every file
    @throws RuntimeError if the Modelfile's FROM lines are not local GGUF files, or their count
            differs from the local model's blobs
    """
    text = modelfile.read_text(encoding="utf-8")
    sources = from_paths(text)
    if not sources or not all(s.startswith("./") and s.endswith(".gguf") for s in sources):
        raise RuntimeError(f"{modelfile.name}: every FROM must be a ./<file>.gguf next to it")
    if len(sources) != len(blobs):
        raise RuntimeError(f"{modelfile.name}: {len(sources)} FROM lines, "
                           f"local model has {len(blobs)}")
    mf_sha, mf_size = sha256_file(modelfile)
    files = [{"name": Path(s).name, "sha256": b["sha256"], "size": b["size"]}
             for s, b in zip(sources, blobs)]
    files.append({"name": "Modelfile", "sha256": mf_sha, "size": mf_size})
    folder = model.name.split(":", 1)[0].replace("/", "-")
    return {"kind": "hf", "path": f"{HF_MODELS_DIR}/{folder}",
            "modelfile": modelfile.relative_to(HERE).as_posix(), "files": files}


def render(lock: dict[str, Any]) -> str:
    """
    @param lock the lock
    @return its stable JSON text (two-space indent, trailing newline)
    """
    return json.dumps(lock, indent=2, ensure_ascii=False) + "\n"


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """
    @param argv command-line arguments, or None for sys.argv
    @return the parsed arguments
    """
    p = argparse.ArgumentParser(description="Write models.lock.json from the local Ollama.")
    p.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL, help="the local Ollama")
    p.add_argument("--output", type=Path, default=LOCK_PATH)
    p.add_argument("--offline", action="store_true", help="skip the public-registry comparison")
    p.add_argument("--check", action="store_true", help="compare with --output instead of writing")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """
    @param argv command-line arguments, or None for sys.argv
    @return 0 when written (or up to date with --check), 1 when out of date or a check failed
    """
    args = parse_args(argv)
    with httpx.Client(base_url=args.ollama_url, timeout=60.0) as ollama:
        registry = None if args.offline else httpx.Client(
            timeout=30.0, headers={"User-Agent": "qgen-make-lock"})
        try:
            lock = build_lock(app_models(), ollama, registry)
        except (RuntimeError, httpx.HTTPError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        finally:
            if registry is not None:
                registry.close()
    text = render(lock)
    if args.check:
        current = args.output.read_text(encoding="utf-8") if args.output.is_file() else ""
        if current != text:
            print(f"{args.output.name} is out of date; run make_lock.py", file=sys.stderr)
            return 1
        print(f"{args.output.name} is up to date")
        return 0
    args.output.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {args.output.name}: {len(lock['models'])} models, "
          f"Ollama {lock['ollama_version']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
