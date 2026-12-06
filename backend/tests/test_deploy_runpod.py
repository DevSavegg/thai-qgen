"""
Tests for the pod-side kit in deploy/runpod/: provision.py, make_lock.py, push_models.py,
launch_inference.py, start.sh and the committed models.lock.json. Nothing here reaches RunPod,
Hugging Face, a model registry or a real Ollama: HTTP goes to httpx.MockTransport fakes, and
Ollama and the Hugging Face API are small in-memory fakes.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
import types
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[2]
DEPLOY = ROOT / "deploy" / "runpod"
SECRET = "sentinel-secret-" + "z" * 30


def load(name: str):
    """
    @param name a module file name in deploy/runpod without ".py"
    @return the module, freshly loaded
    """
    module_name = f"qgen_deploy_{name}"
    spec = importlib.util.spec_from_file_location(module_name, DEPLOY / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module  # dataclasses look their module up while the class is built
    spec.loader.exec_module(module)
    return module


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def no_secrets_env(monkeypatch):
    """Sets every secret the scripts read to a sentinel, so no real .env value is ever consulted."""
    for name in ("RUNPOD_API_KEY", "QGEN_OLLAMA_TOKEN", "QGEN_HF_READ_TOKEN", "HF_TOKEN"):
        monkeypatch.setenv(name, f"{SECRET}-{name}")
    monkeypatch.setenv("QGEN_HF_MODEL_REPO", "example-org/private-models")
    monkeypatch.delenv("PUBLIC_KEY", raising=False)


# --- the committed lock ----------------------------------------------------------------------

def test_lock_has_every_app_model_with_its_source():
    make_lock = load("make_lock")
    lock = json.loads((DEPLOY / "models.lock.json").read_text(encoding="utf-8"))
    names = {m["name"] for m in lock["models"]}
    assert {m.name for m in make_lock.app_models()} <= names
    assert lock["schema"] == make_lock.LOCK_SCHEMA and lock["ollama_version"]
    for model in lock["models"]:
        assert model["source"]["kind"] in ("ollama", "hf")
        assert len(model["digest"]) == 64 and model["blobs"]


def test_private_models_pin_the_committed_modelfile_and_gguf():
    lock = json.loads((DEPLOY / "models.lock.json").read_text(encoding="utf-8"))
    private = [m for m in lock["models"] if m["source"]["kind"] == "hf"]
    assert private, "the fine-tuned generator must come from the private repo"
    for model in private:
        files = {f["name"]: f for f in model["source"]["files"]}
        modelfile = DEPLOY / model["source"]["modelfile"]
        assert files["Modelfile"]["sha256"] == sha(modelfile.read_bytes())
        ggufs = [n for n in files if n.endswith(".gguf")]
        named = load("make_lock").from_paths(modelfile.read_text(encoding="utf-8"))
        assert [f"./{n}" for n in ggufs] == named
        assert [files[n]["sha256"] for n in ggufs] == [b["sha256"] for b in model["blobs"]]


def test_lock_and_modelfiles_have_no_machine_paths():
    for path in [DEPLOY / "models.lock.json", *(DEPLOY / "modelfiles").glob("*")]:
        text = path.read_text(encoding="utf-8")
        assert ":\\" not in text and "/Users/" not in text and "\r\n" not in text


# --- make_lock -------------------------------------------------------------------------------

def test_registry_urls():
    make_lock = load("make_lock")
    assert make_lock.registry_manifest_url("bge-m3:latest") == \
        "https://registry.ollama.ai/v2/library/bge-m3/manifests/latest"
    assert make_lock.registry_manifest_url("scb10x/typhoon-ocr1.5-3b:latest") == \
        "https://registry.ollama.ai/v2/scb10x/typhoon-ocr1.5-3b/manifests/latest"
    assert make_lock.registry_manifest_url("hf.co/org/repo-gguf:Q4_K_M") == \
        "https://hf.co/v2/org/repo-gguf/manifests/Q4_K_M"


def fake_ollama_and_blob(tmp_path, content=b"gguf-bytes", name="gen:latest", digest="d" * 64):
    """
    @return (Ollama transport, blob path) for one model whose FROM points at a blob in tmp_path
    """
    blob = tmp_path / f"sha256-{sha(content)}"
    blob.write_bytes(content)

    def handler(request):
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "0.40.19"})
        if request.url.path == "/api/tags":
            return httpx.Response(
                200, json={"models": [{"name": name, "digest": digest, "size": 10}]})
        return httpx.Response(200, json={"modelfile": f"FROM {blob}\nTEMPLATE x\n",
                                         "details": {"family": "f"},
                                         "capabilities": ["completion"]})

    return httpx.MockTransport(handler), blob


def test_build_lock_public_model_needs_matching_registry_digest(tmp_path, monkeypatch):
    make_lock = load("make_lock")
    monkeypatch.setattr(make_lock, "MODELFILES_DIR", tmp_path / "none")
    transport, blob = fake_ollama_and_blob(tmp_path)
    manifest = b'{"schemaVersion":2}'
    model = make_lock.AppModel("gen:latest", ("gen",), ("generator",), True, True)
    with httpx.Client(base_url="http://ollama", transport=transport) as ollama:
        good = httpx.Client(
            transport=httpx.MockTransport(lambda r: httpx.Response(200, content=manifest)))
        with pytest.raises(RuntimeError, match="no longer serves"):
            make_lock.build_lock([model], ollama, good, log=lambda *a: None)
        lock = make_lock.build_lock(
            [model], ollama, None, log=lambda *a: None)
    entry = lock["models"][0]
    assert entry["blobs"] == [{"sha256": sha(b"gguf-bytes"), "size": 10}]
    assert entry["source"] == {"kind": "ollama", "pull": "gen:latest"}
    assert str(blob) not in make_lock.render(lock)


def test_build_lock_accepts_registry_digest_equal_to_local(tmp_path, monkeypatch):
    make_lock = load("make_lock")
    monkeypatch.setattr(make_lock, "MODELFILES_DIR", tmp_path / "none")
    manifest = b'{"schemaVersion":2,"layers":[]}'
    transport, _ = fake_ollama_and_blob(tmp_path, digest=sha(manifest))
    model = make_lock.AppModel("gen:latest", (), ("generator",), True, False)
    registry = httpx.Client(
        transport=httpx.MockTransport(lambda r: httpx.Response(200, content=manifest)))
    with httpx.Client(base_url="http://ollama", transport=transport) as ollama:
        lock = make_lock.build_lock([model], ollama, registry, log=lambda *a: None)
    assert lock["models"][0]["source"] == {"kind": "ollama", "pull": "gen:latest"}


def test_build_lock_rejects_a_blob_that_does_not_match_its_name(tmp_path, monkeypatch):
    make_lock = load("make_lock")
    monkeypatch.setattr(make_lock, "MODELFILES_DIR", tmp_path / "none")
    transport, blob = fake_ollama_and_blob(tmp_path)
    blob.write_bytes(b"tampered")
    model = make_lock.AppModel("gen:latest", (), ("generator",), True, False)
    with httpx.Client(base_url="http://ollama", transport=transport) as ollama:
        with pytest.raises(RuntimeError, match="does not match its name"):
            make_lock.build_lock([model], ollama, None, log=lambda *a: None)


def test_build_lock_private_model_records_modelfile_and_files(tmp_path, monkeypatch):
    make_lock = load("make_lock")
    mf_dir = tmp_path / "modelfiles"
    mf_dir.mkdir()
    (mf_dir / "gen.Modelfile").write_text("FROM ./gen-Q4.gguf\nPARAMETER stop x\n",
                                          encoding="utf-8")
    monkeypatch.setattr(make_lock, "MODELFILES_DIR", mf_dir)
    monkeypatch.setattr(make_lock, "HERE", tmp_path)
    transport, _ = fake_ollama_and_blob(tmp_path)
    model = make_lock.AppModel("gen:latest", (), ("generator",), True, True)
    with httpx.Client(base_url="http://ollama", transport=transport) as ollama:
        lock = make_lock.build_lock([model], ollama, None, log=lambda *a: None)
    source = lock["models"][0]["source"]
    assert source["kind"] == "hf" and source["path"] == "models/gen"
    assert source["modelfile"] == "modelfiles/gen.Modelfile"
    assert [f["name"] for f in source["files"]] == ["gen-Q4.gguf", "Modelfile"]
    assert source["files"][0]["sha256"] == sha(b"gguf-bytes")


# --- provision -------------------------------------------------------------------------------

def private_lock(gguf: bytes, modelfile: bytes, digest: str = "e" * 64) -> dict:
    return {"ollama_version": "0.40.19", "models": [
        {"name": "pub:latest", "aliases": ["pub"], "roles": ["embedder"], "required": True,
         "warm": True, "digest": "a" * 64, "source": {"kind": "ollama", "pull": "pub:latest"}},
        {"name": "mine:latest", "aliases": ["mine"], "roles": ["generator"], "required": True,
         "warm": True, "digest": digest, "source": {"kind": "hf", "path": "models/mine", "files": [
             {"name": "mine.gguf", "sha256": sha(gguf), "size": len(gguf)},
             {"name": "Modelfile", "sha256": sha(modelfile), "size": len(modelfile)}]}},
        {"name": "extra:7b", "aliases": ["extra"], "roles": ["generator"], "required": False,
         "warm": False, "digest": "c" * 64, "source": {"kind": "ollama", "pull": "extra:7b"}},
    ]}


class FakeOllama:
    """In-memory Ollama: pull and create set the digests the test chose."""

    def __init__(self, pulled: dict[str, str], created: dict[str, str],
                 present: dict[str, str] | None = None):
        self.pulled, self.created = pulled, created
        self.models = dict(present or {})
        self.calls: list[tuple] = []

    def version(self):
        return "0.40.19"

    def digests(self):
        return dict(self.models)

    def pull(self, name, log):
        self.calls.append(("pull", name))
        self.models[name] = self.pulled[name]

    def create(self, name, folder):
        self.calls.append(("create", name, sorted(p.name for p in folder.iterdir())))
        self.models[name] = self.created[name]

    def warm(self, entry):
        self.calls.append(("warm", entry["name"]))
        return 0.1


def fake_downloader(models_dir: Path, files: dict[str, bytes], calls: list):
    def download(repo_path, folder):
        calls.append(repo_path)
        target = models_dir / repo_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(files[repo_path])
        return target
    return download


def test_select_models_defaults_to_required_and_takes_aliases():
    provision = load("provision")
    lock = private_lock(b"g", b"m")
    assert [m["name"] for m in provision.select_models(lock, None)] == ["pub:latest", "mine:latest"]
    assert [m["name"] for m in provision.select_models(lock, "all")][-1] == "extra:7b"
    chosen = provision.select_models(lock, "extra, mine")
    assert [m["name"] for m in chosen] == ["mine:latest", "extra:7b"]
    with pytest.raises(provision.ProvisionError):
        provision.select_models(lock, "unknown")


def test_provision_pulls_public_creates_private_and_checks_digests(tmp_path):
    provision = load("provision")
    gguf, mf = b"weights", b"FROM ./mine.gguf\n"
    lock = private_lock(gguf, mf)
    ollama = FakeOllama({"pub:latest": "a" * 64}, {"mine:latest": "e" * 64})
    calls: list = []
    files = {"models/mine/mine.gguf": gguf, "models/mine/Modelfile": mf}
    outcomes = provision.provision(provision.select_models(lock, None), ollama, tmp_path,
                                   fake_downloader(tmp_path, files, calls), log=lambda *a: None)
    assert [(o.action, o.matches) for o in outcomes] == [("pulled", True), ("created", True)]
    assert ("create", "mine:latest", ["Modelfile", "mine.gguf"]) in ollama.calls
    assert calls == ["models/mine/mine.gguf", "models/mine/Modelfile"]


def test_provision_keeps_cached_models_and_skips_downloaded_files(tmp_path):
    provision = load("provision")
    gguf, mf = b"weights", b"FROM ./mine.gguf\n"
    lock = private_lock(gguf, mf)
    ollama = FakeOllama({}, {}, present={"pub:latest": "a" * 64, "mine:latest": "e" * 64})
    outcomes = provision.provision(provision.select_models(lock, None), ollama, tmp_path, None,
                                   log=lambda *a: None)
    assert [o.action for o in outcomes] == ["cached", "cached"] and ollama.calls == []


def test_provision_deletes_a_download_with_the_wrong_sha256(tmp_path):
    provision = load("provision")
    lock = private_lock(b"weights", b"FROM ./mine.gguf\n")
    ollama = FakeOllama({"pub:latest": "a" * 64}, {"mine:latest": "e" * 64})
    files = {"models/mine/mine.gguf": b"corrupted", "models/mine/Modelfile": b"FROM ./mine.gguf\n"}
    outcomes = provision.provision(provision.select_models(lock, "mine"), ollama, tmp_path,
                                   fake_downloader(tmp_path, files, []), log=lambda *a: None)
    assert outcomes[0].action == "failed" and "sha256" in outcomes[0].note
    assert not (tmp_path / "models/mine/mine.gguf").exists()
    assert not any(c[0] == "create" for c in ollama.calls)


def test_provision_reports_a_digest_mismatch(tmp_path):
    provision = load("provision")
    gguf, mf = b"weights", b"FROM ./mine.gguf\n"
    lock = private_lock(gguf, mf)
    ollama = FakeOllama({"pub:latest": "a" * 64}, {"mine:latest": "f" * 64})
    files = {"models/mine/mine.gguf": gguf, "models/mine/Modelfile": mf}
    outcomes = provision.provision(provision.select_models(lock, None), ollama, tmp_path,
                                   fake_downloader(tmp_path, files, []), log=lambda *a: None)
    assert outcomes[1].action == "created" and not outcomes[1].matches


def test_provision_main_fails_on_mismatch_unless_allowed(tmp_path, monkeypatch, capsys):
    provision = load("provision")
    gguf, mf = b"weights", b"FROM ./mine.gguf\n"
    lock_path = tmp_path / "lock.json"
    lock_path.write_text(json.dumps(private_lock(gguf, mf)), encoding="utf-8")
    files = {"models/mine/mine.gguf": gguf, "models/mine/Modelfile": mf}
    monkeypatch.delenv("QGEN_MODELS", raising=False)
    args = ["--lock", str(lock_path), "--models-dir", str(tmp_path / "m"),
            "--report", str(tmp_path / "r.json")]

    def run():
        ollama = FakeOllama({"pub:latest": "a" * 64}, {"mine:latest": "f" * 64})
        code = provision.main(args, download=fake_downloader(tmp_path / "m", files, []),
                              ollama=ollama)
        return code, ollama

    monkeypatch.delenv("QGEN_ALLOW_DIGEST_MISMATCH", raising=False)
    code, ollama = run()
    assert code == 1
    assert ("warm", "pub:latest") in ollama.calls and ("warm", "mine:latest") not in ollama.calls
    monkeypatch.setenv("QGEN_ALLOW_DIGEST_MISMATCH", "1")
    assert run()[0] == 0
    report = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))
    assert [m["action"] for m in report["models"]] == ["pulled", "created"]


def test_provision_without_repo_settings_fails_private_models_only(tmp_path):
    provision = load("provision")
    lock = private_lock(b"g", b"m")
    ollama = FakeOllama({"pub:latest": "a" * 64}, {})
    outcomes = provision.provision(provision.select_models(lock, None), ollama, tmp_path, None,
                                   log=lambda *a: None)
    assert outcomes[0].matches and outcomes[1].action == "failed"
    assert "QGEN_HF_MODEL_REPO" in outcomes[1].note


# --- push_models -----------------------------------------------------------------------------

def push_setup(tmp_path, monkeypatch, gguf=b"weights"):
    push = load("push_models")
    here = tmp_path / "deploy"
    (here / "modelfiles").mkdir(parents=True)
    mf = b"FROM ./mine.gguf\n"
    (here / "modelfiles" / "mine.Modelfile").write_bytes(mf)
    for name in push.DEPLOY_FILES:
        (here / name).write_text(f"# {name}\n", encoding="utf-8")
    lock = private_lock(gguf, mf)
    lock["models"][1]["source"]["modelfile"] = "modelfiles/mine.Modelfile"
    (here / "models.lock.json").write_text(json.dumps(lock), encoding="utf-8")
    monkeypatch.setattr(push, "HERE", here)
    source = tmp_path / "src"
    source.mkdir()
    (source / "mine.gguf").write_bytes(gguf)
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
    return push, lock, here, source, adapter


def test_push_plan_lists_model_files_adapter_and_pod_scripts(tmp_path, monkeypatch):
    push, lock, here, source, adapter = push_setup(tmp_path, monkeypatch)
    plan = push.build_plan(lock, {"mine": source}, {"mine": adapter}, "http://unused")
    assert [u.repo_path for u in plan] == [
        "models/mine/mine.gguf", "models/mine/Modelfile", "models/mine/adapter/adapter_config.json",
        "deploy/start.sh", "deploy/gateway.py", "deploy/provision.py", "deploy/models.lock.json"]
    assert push.verify_hashes(plan, log=lambda *a: None) == []


def test_push_hash_check_catches_a_different_gguf(tmp_path, monkeypatch):
    push, lock, here, source, adapter = push_setup(tmp_path, monkeypatch)
    (source / "mine.gguf").write_bytes(b"other weights")
    plan = push.build_plan(lock, {"mine": source}, {}, "http://unused")
    problems = push.verify_hashes(plan, log=lambda *a: None)
    assert len(problems) == 1 and "models/mine/mine.gguf" in problems[0]


def test_push_dry_run_prints_the_plan_but_no_secret(tmp_path, monkeypatch, capsys, no_secrets_env):
    push, lock, here, source, adapter = push_setup(tmp_path, monkeypatch)
    code = push.main(["--dry-run", "--lock", str(here / "models.lock.json"),
                      "--source", f"mine={source}"])
    out = capsys.readouterr()
    assert code == 0 and "dry run: nothing uploaded" in out.out
    assert "QGEN_HF_MODEL_REPO: set; HF_TOKEN: set" in out.out
    assert SECRET not in out.out + out.err and "example-org" not in out.out + out.err


def git_blob(data: bytes) -> str:
    """
    @param data file content
    @return its git blob id
    """
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


class FakeApi:
    """
    Stands in for huggingface_hub.HfApi. Like the Hub, it keeps files above LFS_BYTES in LFS
    (paths-info reports their sha256) and smaller ones in plain git (paths-info reports the git
    blob id). Every upload_file or create_commit call is one commit.
    """

    LFS_BYTES = 10 * 1024 * 1024
    stored: dict[str, bytes] = {}
    private = True
    commits: list[list[str]] = []

    def __init__(self, token=None):
        self.token = token

    @classmethod
    def reset(cls, stored: dict[str, bytes] | None = None, private: bool = True) -> None:
        cls.stored, cls.commits, cls.private = dict(stored or {}), [], private

    @classmethod
    def uploads(cls) -> list[str]:
        return [path for commit in cls.commits for path in commit]

    def repo_info(self, repo, repo_type):
        return types.SimpleNamespace(private=FakeApi.private)

    def get_paths_info(self, repo, paths, repo_type, expand):
        found = []
        for p in paths:
            if p not in FakeApi.stored:
                continue
            data = FakeApi.stored[p]
            if len(data) > FakeApi.LFS_BYTES:
                found.append(types.SimpleNamespace(path=p, blob_id="0" * 40,
                                                   lfs=types.SimpleNamespace(sha256=sha(data))))
            else:
                found.append(types.SimpleNamespace(path=p, blob_id=git_blob(data), lfs=None))
        return found

    def upload_file(self, *, path_or_fileobj, path_in_repo, repo_id, repo_type, commit_message):
        FakeApi.stored[path_in_repo] = Path(path_or_fileobj).read_bytes()
        FakeApi.commits.append([path_in_repo])

    def create_commit(self, *, repo_id, repo_type, operations, commit_message):
        for op in operations:
            FakeApi.stored[op.path_in_repo] = Path(op.path_or_fileobj).read_bytes()
        FakeApi.commits.append([op.path_in_repo for op in operations])


def test_push_skips_files_already_in_the_repo_and_refuses_public_repos(tmp_path, monkeypatch):
    hub = pytest.importorskip("huggingface_hub")
    big = b"w" * (11 * 1024 * 1024)
    push, lock, here, source, adapter = push_setup(tmp_path, monkeypatch, gguf=big)
    monkeypatch.setattr(hub, "HfApi", FakeApi)
    plan = push.build_plan(lock, {"mine": source}, {}, "http://unused")
    FakeApi.reset({"models/mine/mine.gguf": big})
    sent = push.push(plan, "org/repo", SECRET, log=lambda *a: None)
    assert "models/mine/mine.gguf" not in FakeApi.uploads() and sent == len(plan) - 1
    FakeApi.reset()
    push.push(plan, "org/repo", SECRET, log=lambda *a: None)
    assert "models/mine/mine.gguf" in FakeApi.uploads()
    FakeApi.reset(private=False)
    with pytest.raises(SystemExit, match="public"):
        push.push(plan, "org/repo", SECRET, log=lambda *a: None)


def test_push_sends_small_files_in_one_commit_and_a_rerun_sends_nothing(tmp_path, monkeypatch):
    hub = pytest.importorskip("huggingface_hub")
    big = b"w" * (11 * 1024 * 1024)
    push, lock, here, source, adapter = push_setup(tmp_path, monkeypatch, gguf=big)
    (adapter / "adapter_model.safetensors").write_bytes(b"a" * (11 * 1024 * 1024))
    monkeypatch.setattr(hub, "HfApi", FakeApi)
    plan = push.build_plan(lock, {"mine": source}, {"mine": adapter}, "http://unused")
    FakeApi.reset()
    sent = push.push(plan, "org/repo", SECRET, log=lambda *a: None)
    small = [u.repo_path for u in plan if u.size <= push.LARGE_FILE_BYTES]
    assert sent == len(plan)
    assert FakeApi.commits == [["models/mine/mine.gguf"],
                               ["models/mine/adapter/adapter_model.safetensors"], small]
    FakeApi.commits = []
    assert push.push(plan, "org/repo", SECRET, log=lambda *a: None) == 0
    assert FakeApi.commits == []


def test_push_resends_only_the_files_that_changed(tmp_path, monkeypatch):
    hub = pytest.importorskip("huggingface_hub")
    push, lock, here, source, adapter = push_setup(tmp_path, monkeypatch)
    (adapter / "adapter_model.safetensors").write_bytes(b"a" * (11 * 1024 * 1024))
    monkeypatch.setattr(hub, "HfApi", FakeApi)
    plan = push.build_plan(lock, {"mine": source}, {"mine": adapter}, "http://unused")
    FakeApi.reset()
    push.push(plan, "org/repo", SECRET, log=lambda *a: None)
    (adapter / "adapter_model.safetensors").write_bytes(b"b" * (11 * 1024 * 1024))
    (here / "start.sh").write_text("# start.sh, changed\n", encoding="utf-8")
    plan = push.build_plan(lock, {"mine": source}, {"mine": adapter}, "http://unused")
    FakeApi.commits = []
    assert push.push(plan, "org/repo", SECRET, log=lambda *a: None) == 2
    assert FakeApi.commits == [["models/mine/adapter/adapter_model.safetensors"],
                               ["deploy/start.sh"]]


def test_push_fails_when_the_repo_reports_other_content(tmp_path, monkeypatch):
    hub = pytest.importorskip("huggingface_hub")
    push, lock, here, source, adapter = push_setup(tmp_path, monkeypatch)
    monkeypatch.setattr(hub, "HfApi", FakeApi)
    plan = push.build_plan(lock, {"mine": source}, {}, "http://unused")
    FakeApi.reset()
    monkeypatch.setattr(FakeApi, "create_commit", lambda self, **kw: None)  # commit lost
    with pytest.raises(SystemExit, match="different content"):
        push.push(plan, "org/repo", SECRET, log=lambda *a: None)


def test_push_models_without_a_gguf_source_says_how_to_give_one(no_secrets_env, capsys):
    push = load("push_models")
    code = push.main(["--dry-run", "--skip-hash", "--ollama-url", "http://127.0.0.1:9"])
    err = capsys.readouterr().err
    assert code == 1 and "no local Ollama blob" in err and "--source" in err


# --- launch_inference ------------------------------------------------------------------------

def test_launch_inference_help_works_without_the_training_kit():
    result = subprocess.run([sys.executable, str(DEPLOY / "launch_inference.py"), "--help"],
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0 and "create" in result.stdout and "stop" in result.stdout


def test_inference_body_exposes_only_the_gateway_and_runs_the_bootstrap():
    launch = load("launch_inference")
    body = launch.build_inference_body(gpu_id="NVIDIA L4", gateway_token=SECRET,
                                       hf_token=SECRET + "h", hf_repo="org/repo", image="img",
                                       max_hours=2.5)
    assert body["ports"] == ["8080/http"] and body["cmd"][:2] == ["bash", "-c"]
    assert body["env"]["QGEN_MAX_HOURS"] == "2.5" and body["env"]["QGEN_GATEWAY_TOKEN"] == SECRET
    assert "startSsh" not in body and "PUBLIC_KEY" not in body["env"]
    safe = json.dumps(launch.redact_body(body))
    assert SECRET not in safe


def test_bootstrap_and_start_script_parse_as_bash():
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("bash not available")
    launch = load("launch_inference")
    for script in (launch.BOOTSTRAP, (DEPLOY / "start.sh").read_text(encoding="utf-8")):
        result = subprocess.run([bash, "-n"], input=script, capture_output=True, text=True,
                                timeout=30)
        assert result.returncode == 0, result.stderr
    assert b"\r\n" not in (DEPLOY / "start.sh").read_bytes()


def runpod_transport(log: list):
    def handler(request):
        body = json.loads(request.content) if request.content else None
        log.append((request.method, request.url.path, body))
        if request.url.path == "/v2/catalog/gpus":
            return httpx.Response(200, json={"gpus": [
                {"id": "NVIDIA GeForce RTX 4090", "memory": 24,
                 "price": {"secure": 0.69, "community": 0.34}, "availability": "HIGH"}]})
        if request.method == "POST" and request.url.path == "/v2/pods":
            return httpx.Response(201, json={"id": "abc123", "status": "PROVISIONING", "cost": 0.69,
                                             "gpu": {"id": body["gpu"]["id"]}, "env": body["env"]})
        if request.url.path.endswith("/action"):
            return httpx.Response(200, json={"id": "abc123"})
        if request.url.path == "/v2/pods/abc123":
            return httpx.Response(200, json={"id": "abc123", "status": "RUNNING", "cost": 0.69,
                                             "gpu": {"id": "NVIDIA GeForce RTX 4090"}})
        return httpx.Response(404, json={"title": "not found"})
    return httpx.MockTransport(handler)


def training_kit():
    launch = load("launch_inference")
    if not launch.TRAINING_LAUNCH.is_file():
        pytest.skip("training/runpod/launch.py not present")
    return launch, launch.load_training_launch()


def test_create_prints_price_and_url_but_no_secret(no_secrets_env, capsys):
    launch, kit = training_kit()
    log: list = []
    code = launch.main(["create", "--gpu", "4090", "--max-hours", "2"],
                       transport=runpod_transport(log), launch=kit)
    out = capsys.readouterr()
    assert code == 0
    assert "$0.69/h" in out.out and "about $1.38 for 2 h" in out.out
    assert "QGEN_OLLAMA_URL=https://abc123-8080.proxy.runpod.net" in out.out
    assert SECRET not in out.out + out.err
    create = next(body for method, path, body in log if method == "POST" and path == "/v2/pods")
    assert create["env"]["QGEN_GATEWAY_TOKEN"] == f"{SECRET}-QGEN_OLLAMA_TOKEN"
    # the pod gets the read token, not the write token in HF_TOKEN
    assert create["env"]["HF_TOKEN"] == f"{SECRET}-QGEN_HF_READ_TOKEN"
    assert create["ports"] == ["8080/http"]


def test_create_refuses_without_a_read_token(no_secrets_env, monkeypatch, capsys, tmp_path):
    launch, kit = training_kit()
    monkeypatch.setenv("QGEN_HF_READ_TOKEN", "")
    monkeypatch.setattr(launch, "read_setting",
                        lambda name, env=None, dotenv=tmp_path / "none":
                        launch.os.environ.get(name) or None)
    log: list = []
    assert launch.main(["create"], transport=runpod_transport(log), launch=kit) == 2
    assert not any(path == "/v2/pods" for _, path, _ in log)
    assert "QGEN_HF_READ_TOKEN" in capsys.readouterr().err


def test_dry_run_create_shows_the_body_without_secrets(no_secrets_env, capsys):
    launch, kit = training_kit()
    assert launch.main(["--dry-run", "create"], launch=kit) == 0
    out = capsys.readouterr().out
    assert "DRY RUN: POST https://api.runpod.io/v2/pods" in out
    assert "<QGEN_GATEWAY_TOKEN: not shown>" in out
    assert SECRET not in out


@pytest.mark.parametrize("command", ["stop", "start"])
def test_stop_and_start_use_the_pod_action_endpoint(no_secrets_env, command, capsys):
    launch, kit = training_kit()
    log: list = []
    assert launch.main([command, "abc123"], transport=runpod_transport(log), launch=kit) == 0
    assert log == [("POST", "/v2/pods/abc123/action", {"action": command})]


def test_status_checks_the_gateway_and_digests(no_secrets_env, capsys):
    launch, kit = training_kit()
    lock = json.loads((DEPLOY / "models.lock.json").read_text(encoding="utf-8"))
    tags = {"models": [{"name": m["name"], "digest": m["digest"]} for m in lock["models"]]}

    def gateway(request):
        if request.headers.get("authorization") != f"Bearer {SECRET}-QGEN_OLLAMA_TOKEN":
            return httpx.Response(401, json={"error": "missing or invalid bearer token"})
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "0.40.19"})
        return httpx.Response(200, json=tags)

    code = launch.main(["status", "abc123"], transport=runpod_transport([]),
                       gateway_transport=httpx.MockTransport(gateway), launch=kit)
    out = capsys.readouterr().out
    assert code == 0 and "gateway: reachable, Ollama 0.40.19" in out
    assert out.count("match ") == len(lock["models"]) and SECRET not in out


def test_token_command_writes_once_and_never_prints(tmp_path):
    launch = load("launch_inference")
    dotenv = tmp_path / ".env"
    dotenv.write_text("RUNPOD_API_KEY=keep-me\n", encoding="utf-8")
    assert launch.write_token(dotenv) == "written"
    first = dotenv.read_text(encoding="utf-8")
    assert launch.write_token(dotenv) == "kept" and dotenv.read_text(encoding="utf-8") == first
    assert launch.write_token(dotenv, rotate=True) == "written"
    lines = dotenv.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "RUNPOD_API_KEY=keep-me" and len(lines) == 2 and lines[1] not in first
    assert len(lines[1].split("=", 1)[1]) >= 40
