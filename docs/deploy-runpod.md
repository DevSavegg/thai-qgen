# Remote inference on a RunPod GPU pod

This runbook moves model inference to a rented GPU while the web app, the API, SQLite, Qdrant and
the lesson files stay on the host machine. It covers the one-time setup, the launch, the checks
before use, the fallback, and shutting the pod down so it stops billing.

Contents

- [1. What runs where](#1-what-runs-where)
- [2. One-time setup](#2-one-time-setup)
- [3. Publish the models and pod scripts](#3-publish-the-models-and-pod-scripts)
- [4. Launch the pod](#4-launch-the-pod)
- [5. Point the app at the pod](#5-point-the-app-at-the-pod)
- [6. Health check](#6-health-check)
- [7. Fallback to the local Ollama](#7-fallback-to-the-local-ollama)
- [8. Stop the pod after use](#8-stop-the-pod-after-use)
- [9. Cost](#9-cost)
- [10. Privacy and secrets](#10-privacy-and-secrets)
- [11. Troubleshooting](#11-troubleshooting)
- [12. Design notes](#12-design-notes)

## 1. What runs where

On the host machine:

- the web app, the JSON API, the worker and the `qgen` pipeline;
- the SQLite accounts, the Qdrant library and the lesson files;
- `QGEN_OLLAMA_URL`, which points at the pod's HTTPS URL.

On the GPU pod:

- Ollama, pinned to the version in `models.lock.json` and listening on 127.0.0.1 only;
- `gateway.py`, a bearer-token reverse proxy on port 8080, the only exposed port;
- the locked models, verified by sha256 and Ollama digest.

The split is at the model calls. All four model roles (generator, checker, embedder, OCR) already
reach Ollama over HTTP through one setting, `QGEN_OLLAMA_URL`, so the remote protocol is Ollama's
own HTTP API over HTTPS. Pipeline orchestration and data stay on the host: a pod's container disk is
lost when it stops, and every page request would otherwise cross the internet.

Request path: app on the host, then HTTPS to `https://<pod-id>-8080.proxy.runpod.net` (RunPod's
proxy), then `gateway.py` (checks `Authorization: Bearer <token>`), then Ollama on 127.0.0.1:11434.

| File | Role |
|---|---|
| `backend/qgen/remote.py` | Client: bearer header, streaming, retries, fallback, digests |
| `deploy/runpod/gateway.py` | Authenticating, streaming reverse proxy in front of Ollama |
| `deploy/runpod/start.sh` | Pod boot: self-stop timer, Ollama, `provision.py`, gateway |
| `deploy/runpod/provision.py` | Pulls, downloads, creates, verifies and warms the models |
| `deploy/runpod/models.lock.json` | Every model the app uses: digest, GGUF sha256, source |
| `deploy/runpod/modelfiles/` | Modelfiles of locally created models |
| `deploy/runpod/make_lock.py` | Writes the lock from the local Ollama |
| `deploy/runpod/push_models.py` | Uploads private models and pod scripts to the private repo |
| `deploy/runpod/launch_inference.py` | Creates, starts, stops, deletes and checks the pod |

The gateway uses the Python standard library only; `launch_inference.py` uses the RunPod REST API
v2.

Models in the lock (from `make_lock.py`, Ollama 0.40.19):

- `hf.co/typhoon-ai/typhoon2.5-qwen3-4b-gguf:Q4_K_M` (`typhoon`): default generator and checker.
  Public: `ollama pull` (the registry digest equals the local one).
- `qgen-typhoon-sft:latest`: fine-tuned generator (composer preset "Fine-tuned, fast"). Private
  Hugging Face repo: GGUF and Modelfile, then `ollama create`.
- `qwen3:4b-instruct-2507-q4_K_M` (`qwen`): baseline generator preset. Public: `ollama pull`.
- `bge-m3:latest`: embedder (retrieval, duplicate check). Public: `ollama pull`.
- `scb10x/typhoon-ocr1.5-3b:latest` (`typhoon-ocr`): OCR for image-only pages. Public:
  `ollama pull`.
- `gemma3:4b` (`gemma`): optional, not used by the app's defaults. Public: `ollama pull`, only with
  `--models all`.

A public model is used only when its registry still serves the exact tested build: `make_lock.py`
compares each registry manifest's sha256 with the local digest and refuses the lock otherwise.

## 2. One-time setup

All settings go into the repository's `.env` (git-ignored). No command prints their values.

1. **RunPod API key.** RunPod console, Settings, API Keys: create a key and set
   `RUNPOD_API_KEY=...`.
2. **Private model repo.** On huggingface.co, New, Model: choose an owner and a name, set visibility
   to **Private**, create it. Set `QGEN_HF_MODEL_REPO=<owner>/<name>`. `push_models.py` refuses to
   upload to a repo that is not private.
3. **Two Hugging Face tokens.** Settings, Access Tokens, Create new token, Fine-grained:
   - a **write** token with "Write access to contents/settings" on that one repo: `HF_TOKEN=...`.
     It stays on the host and is used only by `push_models.py`;
   - a **read** token with "Read access to contents" on that one repo: `QGEN_HF_READ_TOKEN=...`.
     This is the only Hugging Face token that goes to a pod. `launch_inference.py create` refuses to
     run without it, so the write token never leaves the host.
4. **Gateway token.** `uv run python deploy/runpod/launch_inference.py token` writes a random
   43-character `QGEN_OLLAMA_TOKEN` into `.env` without printing it. The host sends it to the pod,
   and the pod's gateway requires it. `token --rotate` replaces it (pods created before keep the old
   one).

## 3. Publish the models and pod scripts

```bash
# the lock still matches the local Ollama (and the public registries still serve the public models)
uv run python deploy/runpod/make_lock.py --check
# the same check against the local Ollama only, with no request to any registry
uv run python deploy/runpod/make_lock.py --check --offline
# list and hash what would be sent, then send it
uv run --group training python deploy/runpod/push_models.py --dry-run \
    --adapter qgen-typhoon-sft=<adapter-dir>
uv run --group training python deploy/runpod/push_models.py --adapter qgen-typhoon-sft=<adapter-dir>
```

- `make_lock.py --check` exits 1 when a model changed; then run `make_lock.py` without `--check` and
  commit the new lock. It calls only metadata endpoints of the local Ollama (`/api/tags`,
  `/api/show`) and hashes the GGUF blobs (about one minute for the six models). Without
  `--offline` it also fetches each public model's manifest from its registry (`registry.ollama.ai`
  or `hf.co`; a few hundred bytes of metadata, no weights) to confirm the registry still serves the
  locked build. With `--offline` nothing leaves the machine and that comparison is skipped.
- `push_models.py` uploads `models/qgen-typhoon-sft/qgen-typhoon-sft-Q4_K_M.gguf` (2.50 GB) and its
  `Modelfile`, the LoRA adapter under `models/qgen-typhoon-sft/adapter/` (0.28 GB, for the record,
  optional), and the pod scripts under `deploy/`. The GGUF is read from the local Ollama's own blob
  of the tested model (or from `--source qgen-typhoon-sft=<folder>`), and every file pinned in the
  lock is hashed before anything is sent.
- Every file is compared with the repo before it is sent (sha256 for files stored in LFS, the git
  blob id for small files), so a second run with nothing changed uploads nothing and makes no
  commit. Each large file goes in its own commit and the changed small files share one commit; an
  interrupted upload continues from the chunks already stored, so re-running the same command
  resumes it.
- After any change to `start.sh`, `gateway.py`, `provision.py` or the lock, run `push_models.py`
  again: pods fetch those files from the repo at boot.

## 4. Launch the pod

```bash
uv run python deploy/runpod/launch_inference.py gpus              # prices and stock now
uv run python deploy/runpod/launch_inference.py --dry-run create  # the request, secrets hidden
uv run python deploy/runpod/launch_inference.py create --max-hours 3 --wait
```

`create` prints the price of each GPU type it will try (from the RunPod catalog), creates the pod on
the first type with capacity (default order A40, RTX 4090, L4, RTX A5000, RTX 3090; Secure Cloud),
and prints the two settings for the host:

```
QGEN_OLLAMA_URL=https://<pod-id>-8080.proxy.runpod.net
QGEN_OLLAMA_FALLBACK_URL=http://127.0.0.1:11434
```

What the pod does at boot (`start.sh`):

1. Starts the self-stop timer (`--max-hours`, default 3; the deadline survives a container restart).
2. Installs the Ollama version recorded in the lock and starts it on 127.0.0.1:11434.
3. Runs `provision.py`: `ollama pull` for public models; for the fine-tuned model, downloads the
   GGUF and Modelfile from the private repo, checks both sha256 values, runs `ollama create`; then
   compares every Ollama digest with the lock and warms up the default generator, the checker, the
   fine-tuned model and the embedder.
4. Opens the gateway on port 8080.

A failed step keeps the gateway closed (the host sees the pod as unreachable and uses its fallback)
and leaves logs in `/workspace/qgen-logs/` on the pod and in the RunPod console's container log.
`--wait` polls until the gateway answers; allow up to 30 minutes on a host that has to pull the
container image. Boot time depends on the host and the image cache; launch well before the pod
is needed.

Options: `--gpu l4 --gpu 4090` to choose GPU types, `--cloud COMMUNITY` for lower prices with less
predictable hosts, `--models all` to include optional models, `--ssh` to also start sshd with a
public key (exposes 22/tcp), `--revision <tag>` to boot from a fixed revision of the private repo.

## 5. Point the app at the pod

Set the two variables printed by `create` in the shell that starts the app, then restart it (the URL
is read at start-up). `QGEN_OLLAMA_TOKEN` is read from `.env`.

```powershell
$env:QGEN_OLLAMA_URL = "https://<pod-id>-8080.proxy.runpod.net"
$env:QGEN_OLLAMA_FALLBACK_URL = "http://127.0.0.1:11434"
```

```bash
export QGEN_OLLAMA_URL=https://<pod-id>-8080.proxy.runpod.net
export QGEN_OLLAMA_FALLBACK_URL=http://127.0.0.1:11434
```

What changes for a remote URL (`backend/qgen/remote.py`):

- Every request to that URL carries `Authorization: Bearer <QGEN_OLLAMA_TOKEN>`; no other host gets
  it.
- Chat and generate calls stream their reply and the client joins it, so no single HTTP response
  waits for the whole answer; RunPod's proxy closes a request after 100 s without a response
  (HTTP 524).
- Connect errors, read timeouts, broken streams and HTTP 502, 503, 504 and 524 are retried up to
  3 times in all, after 1 s and 2 s. Calls that already send a fixed seed send the same seed again.
- Local URLs (127.0.0.1, localhost, ::1, 0.0.0.0) keep the earlier non-streaming requests, so
  local results do not change.
- The composer starts on the "Fine-tuned, fast" preset, and a request to `POST /api/jobs` without
  a preset uses it. With a local URL both start on "Typhoon, full prompt". The other presets stay
  selectable (`REMOTE_DEFAULT_PRESET` in `backend/qgen_api/presets.py`).

## 6. Health check

```bash
uv run python deploy/runpod/launch_inference.py status <pod-id>
```

prints the pod state, price per hour, the gateway's reachability, Ollama version and round trip, and
one line per locked model (`match`, `mismatch` or `missing`). By hand, with the token taken from the
environment so it is not typed or echoed:

```bash
curl -s -H "Authorization: Bearer $QGEN_OLLAMA_TOKEN" \
    https://<pod-id>-8080.proxy.runpod.net/api/version
```

In the app, `GET /api/health` reports the same server in its `inference` field: backend `remote`
or `local`, reachable, round-trip milliseconds, and, for a signed-in owner only, each model's
`digest_match` (true or false for locked models on the pod, null otherwise). The check sends the bearer token like every other
request, so a healthy pod shows `reachable: true`; while the local fallback is active it reports the
local server.

Checklist before use:

1. `status` shows every required model as `match` and no warning.
2. Generate one five-question set from a public demo lesson with the default preset, and one with
   the fine-tuned preset; both should finish without retries in the server log.
3. Upload one image-only page of a public document to exercise OCR.

Digest meanings: an embedder mismatch turns dense search off for existing lessons, because vectors
from different weights cannot be compared, and the status says so; a generator, checker or OCR
mismatch is a warning, because results may differ from the measured ones. These checks apply only
to the pod. In local mode, and while the local fallback is active, nothing is blocked and no digest
warning appears: lessons indexed locally were embedded by the local weights.

## 7. Fallback to the local Ollama

With `QGEN_OLLAMA_FALLBACK_URL` set, the client checks the pod (`GET /api/version`, 5 s timeout)
when it builds model clients for a job, and uses the local Ollama while the pod is unreachable or
rejects the token. One check decides for 30 s, so all clients of one job use the same server, and a
job never switches servers mid-run. The status shows `fallback.active: true` with the reason.

The fallback only helps if the local Ollama has the same models (`make_lock.py --check` passes on
that machine). To leave remote mode completely, unset `QGEN_OLLAMA_URL` and restart the app.

## 8. Stop the pod after use

```bash
# GPU billing ends; /workspace is kept
uv run python deploy/runpod/launch_inference.py stop <pod-id>
# all billing ends; asks for the pod id
uv run python deploy/runpod/launch_inference.py delete <pod-id>
# confirm nothing is left running
uv run python deploy/runpod/launch_inference.py list
```

- `stop` keeps the 50 GB `/workspace` volume (Ollama store, downloads), so `start <pod-id>` comes
  back without downloading again. A stopped pod still bills for that volume until it is deleted, and
  it resumes only on the same physical host, which may have no free GPU at that moment.
- `delete` removes the pod and its volume; the next `create` downloads everything again.
- `--max-hours` is the safety net: `start.sh` stops the pod from inside after that many hours,
  through `runpodctl` or RunPod's API with the pod's own key. It does not delete the pod.
- Unset `QGEN_OLLAMA_URL` on the host afterwards, or the app keeps trying the stopped pod (and uses
  the fallback if one is set).

## 9. Cost

RunPod catalog, Secure Cloud, accessed 2026-12-05 (prices and stock change; `gpus` shows the current
ones and `create` prints them before creating anything):

| GPU | VRAM | Secure $/h | Community $/h | Stock then | 3 h session (Secure) |
|---|---|---|---|---|---|
| NVIDIA A40 | 48 GB | 0.59 | 0.35 | low | about $1.77 |
| NVIDIA L4 | 24 GB | 0.69 | 0.44 | low | about $2.07 |
| NVIDIA GeForce RTX 4090 | 24 GB | 0.89 | 0.34 | low | about $2.67 |
| NVIDIA RTX A5000 | 24 GB | 0.27 | 0.16 | none | about $0.81 |
| NVIDIA GeForce RTX 3090 | 24 GB | 0.50 | 0.22 | none | about $1.50 |

The pod bills from creation until it is stopped (GPU) or deleted (volume), whether or not it serves
requests, so create it shortly before it is needed: the boot (image pull, Ollama install, about
12 GB of model downloads, warm-up) is billed too. The private Hugging Face repo holds about 2.8 GB.

## 10. Privacy and secrets

- **Only public or demo lessons in remote mode.** Lesson text, retrieved chunks and rendered page
  images for OCR travel to the pod over HTTPS and are processed on rented third-party hardware. Keep
  the private evaluation corpus and any other non-public course material off the pod: switch
  `QGEN_OLLAMA_URL` back to the local Ollama before working with them.
- The pod keeps no lesson data: Ollama holds requests in memory only, and nothing is written to
  `/workspace` except models and logs. The gateway logs method, path and status, never bodies or
  headers.
- Fine-tuned weights go only to the **private** repo. They are derived from training data that
  includes SciQ (CC BY-NC 3.0); they are not published.
- `QGEN_GATEWAY_TOKEN`, `HF_TOKEN` (the read token) and the repo id are pod environment variables:
  anyone with access to the RunPod account can read them in the console. Rotate the gateway token
  (`launch_inference.py token --rotate`) and revoke the read token if the account is shared.
- The gateway forwards only inference and metadata routes (`/api/chat`, `/api/generate`,
  `/api/embed`, `/api/embeddings`, `/api/show`, `/api/tags`, `/api/ps`, `/api/version`); model
  management (pull, push, create, copy, delete) answers 403, so a leaked token cannot replace a
  model.

## 11. Troubleshooting

Each entry gives the symptom, the likely cause, then what to do.

- **`401` from the gateway, status "the gateway rejected the token".** `QGEN_OLLAMA_TOKEN` on the
  host differs from the pod's (rotated after create). Create a new pod, or set the old token.
- **`502` for minutes after create.** The pod is still booting (image pull, Ollama install,
  downloads). Wait; `status` shows "gateway not ready yet"; read the container log in the RunPod
  console.
- **`502` that never ends.** A boot step failed; the gateway stays closed on purpose. Read the
  container log or `/workspace/qgen-logs/provision.json`, fix the cause, run `push_models.py`, then
  `stop` and `start`.
- **`provision.json` says "sha256 ... differs from the lock".** An incomplete or wrong upload. Run
  `push_models.py` again; it re-uploads files whose content differs.
- **Digest `mismatch` for a public model.** The registry now serves a different build, and
  `make_lock.py` fails the same way on the host. Add its Modelfile under `deploy/runpod/modelfiles/`
  and push it privately, or accept the warning.
- **Digest `mismatch` for the fine-tuned model.** A different Ollama version runs on the pod. Keep
  `OLLAMA_VERSION` equal to the lock's `ollama_version`.
- **`524` in the log.** A non-streamed call ran over 100 s. Only `/api/embed` is not streamed; lower
  the embedding batch size.
- **"kept failing after 3 tries".** The pod stopped (`--max-hours`) or the network dropped. Run
  `status`; restart the pod or use the fallback.

## 12. Design notes

**Why a Python gateway and not Caddy.** The gateway is one file (about 370 lines with its
docstrings) on the Python standard library: the pod image already has Python 3, so there is no
binary to download and pin, no extra supply chain, and the same file runs in the local integration
test (`backend/tests/test_remote.py` runs it in front of a fake Ollama and checks the 401 and a
streamed reply). It compares the token in constant time, forwards only the routes listed above, and
flushes every chunk as it arrives, which is what streaming through RunPod's proxy needs. Caddy would
add a static binary, a Caddyfile with a header matcher for the token and a path allowlist, and a
second process to supervise, for throughput this use does not need (a few requests per minute).

**Why digests prove identity.** An Ollama digest is the sha256 of the model's manifest, which lists
the sha256 of every layer: weights, template, parameters, system prompt, license. Equal digests mean
equal files. Recreating `qgen-typhoon-sft:latest` from the pinned GGUF and Modelfile in a separate,
empty Ollama 0.40.19 store gave the same digest as the tested model (`8e6b82420d3f...`). The
manifest addresses its layers by digest only, so the GGUF's file name does not affect it; the
Modelfile's `FROM ./qgen-typhoon-sft-Q4_K_M.gguf` only has to name the GGUF that sits next to it.

**Why the read token.** Pods need to download, never to upload, so the token they receive cannot
change the repo.
