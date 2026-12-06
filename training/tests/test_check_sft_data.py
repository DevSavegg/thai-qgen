"""
Tests for the training kit: training/check_sft_data.py on tiny fixtures, with fake chat templates
and a fake Ollama, and training/runpod/launch.py against a fake RunPod API.

    uv run pytest training/tests/test_check_sft_data.py -q -p no:cacheprovider

No network, no GPU, no jinja2: the renderers here are small Python ChatML implementations.
"""

import importlib.util
import json
import re
import sys
import zlib
from pathlib import Path

import httpx
import pytest

from qgen.planner import Slot
from qgen.prompts import FIELD_ORDER, PROMPT_VERSION, generation_messages
from qgen.schema import Bloom, Difficulty, QuestionForm
from qgen.text import Chunk

SCRIPT = Path(__file__).resolve().parents[2] / "training" / "check_sft_data.py"
_spec = importlib.util.spec_from_file_location("check_sft_data", SCRIPT)
check = importlib.util.module_from_spec(_spec)
sys.modules["check_sft_data"] = check  # dataclasses look their module up while the class is built
_spec.loader.exec_module(check)

TOKEN_RE = re.compile(r"<\|[^|]+\|>|<think>|</think>|\s+|[^\s<]+|<")


class ChatMLRenderer:
    """Typhoon-style template: no default system prompt, no thinking blocks."""

    name = "fake-chatml"
    chat_template = "{% for m in messages %}<|im_start|>...{% endfor %}"
    think_block = ""

    def render(self, messages, *, add_generation_prompt):
        text = ""
        for i, m in enumerate(messages):
            last = i == len(messages) - 1
            prefix = self.think_block if (m["role"] == "assistant" and last) else ""
            text += f"<|im_start|>{m['role']}\n{prefix}{m['content']}<|im_end|>\n"
        if add_generation_prompt:
            text += "<|im_start|>assistant\n" + self.generation_suffix()
        return text

    def generation_suffix(self):
        return ""

    def token_ids(self, messages, *, add_generation_prompt):
        text = self.render(messages, add_generation_prompt=add_generation_prompt)
        return [zlib.crc32(t.encode()) for t in TOKEN_RE.findall(text)]


class HybridThinkingRenderer(ChatMLRenderer):
    """Qwen3 hybrid style: an empty think block before the final assistant answer."""

    name = "fake-qwen3-hybrid"
    chat_template = "... <think> ... enable_thinking ..."
    think_block = "<think>\n\n</think>\n\n"


class BrokenPrefixRenderer(ChatMLRenderer):
    """The generation prompt adds text that the full render doesn't have."""

    def generation_suffix(self):
        return "<think>\n\n</think>\n\n"


PASSAGE = ("Chlorophyll absorbs mainly red and blue light. It reflects green light, which is why "
           "leaves look green. It is easy to understand once you see a leaf under a prism.")


def item(bloom="remember", difficulty="easy", **overrides):
    data = {
        "form": "which",  # the classifier's form of the stem below: rows are labelled with it
        "bloom": bloom,
        "difficulty": difficulty,
        "evidence": "Chlorophyll absorbs mainly red and blue light.",
        "stem": "Which light does chlorophyll absorb mainly?",
        "correct_answer": "Red and blue light",
        "distractors": ["Green light only", "Infrared light", "Ultraviolet light"],
        "rationale": "The lesson says chlorophyll absorbs mainly red and blue light.",
    }
    data.update(overrides)
    return {name: data[name] for name in FIELD_ORDER}  # the order the app's model writes


def short_prompt(slots, passage=PASSAGE, lang="en", title="Photosynthesis", form="which"):
    chunk = Chunk("x", 0, 0, len(passage), passage, None, 40)
    planned = [Slot(i, 0, Bloom(b), Difficulty(d), form=None if form is None else QuestionForm(form))
               for i, (b, d) in enumerate(slots)]
    return generation_messages(chunk, planned, lang, style="short", lesson_title=title)


def record(slots=(("remember", "easy"),), items=None, passage_id="sciq-train-1", **overrides):
    items = items if items is not None else [item(b, d) for b, d in slots]
    row = {
        "prompt": short_prompt(slots),
        "completion": [{"role": "assistant", "content": json.dumps({"items": items}, ensure_ascii=False)}],
        "source": "sciq",
        "passage_id": passage_id,
        "document_id": passage_id,
        "split_group": passage_id,
        "lang": "en",
        "type": "single",
        "n_options": 4,
        "thinking": False,
        "prompt_version": PROMPT_VERSION,
    }
    row.update(overrides)
    return row


def write_jsonl(path, rows, extra_lines=()):
    lines = [json.dumps(r, ensure_ascii=False) for r in rows] + list(extra_lines)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_valid_record_passes_with_token_counts():
    report = check.check_row(record(slots=[("remember", "easy"), ("apply", "hard")]), ChatMLRenderer(), 4096)

    assert report.ok, report.errors
    assert report.warnings == []
    assert report.n_items == 2
    assert 0 < report.prompt_tokens < report.total_tokens
    assert report.completion_tokens == report.total_tokens - report.prompt_tokens


def test_item_count_must_match_the_request():
    row = record(slots=[("remember", "easy"), ("apply", "hard")], items=[item()])

    report = check.check_row(row, ChatMLRenderer(), 4096)

    assert any("1 items, prompt asks for 2" in e for e in report.errors)


def test_items_must_follow_the_slots_in_order():
    row = record(slots=[("remember", "easy"), ("apply", "hard")], items=[item("apply", "hard"), item()])

    report = check.check_row(row, ChatMLRenderer(), 4096)

    assert any("item 1 is (apply, hard) but slot 1 asks for (remember, easy)" in e for e in report.errors)


def test_completion_must_be_a_generated_set():
    row = record(items=[item(distractors=["only one", "two"])])

    report = check.check_row(row, ChatMLRenderer(), 4096)

    assert any("not a valid GeneratedSet" in e and "distractors" in e for e in report.errors)


def test_completion_that_is_not_json_is_rejected():
    row = record()
    row["completion"][0]["content"] = "Sure! Here are your questions."

    report = check.check_row(row, ChatMLRenderer(), 4096)

    assert any("not a valid GeneratedSet" in e for e in report.errors)


@pytest.mark.parametrize(
    "mutate, expected",
    [
        (lambda r: r.pop("completion"), "`completion` must be a non-empty list"),
        (lambda r: r["completion"][0].update(role="user"), "exactly one assistant message"),
        (lambda r: r["prompt"].reverse(), "end with user"),
        (lambda r: r["prompt"][1].update(content="  "), "content` must be a non-empty string"),
        (lambda r: r["prompt"][0].update(name="x"), "only `role` and `content`"),
    ],
)
def test_message_shape_errors(mutate, expected):
    row = record()
    mutate(row)

    report = check.check_row(row, ChatMLRenderer(), 4096)

    assert any(expected in e for e in report.errors), report.errors


def test_record_longer_than_max_length_fails():
    report = check.check_row(record(), ChatMLRenderer(), max_length=20)

    assert any("> --max-length 20" in e for e in report.errors)


def test_hybrid_thinking_template_warns_about_the_inserted_think_block():
    report = check.check_row(record(), HybridThinkingRenderer(), 4096)

    assert report.ok, report.errors
    assert any("<think>" in w and "before the completion" in w for w in report.warnings)


def test_prompt_render_that_is_not_a_prefix_fails():
    report = check.check_row(record(), BrokenPrefixRenderer(), 4096)

    assert any("not a prefix of the full render" in e for e in report.errors)
    assert any("prompt tokens are not a prefix" in e for e in report.errors)


def test_requested_slots_reads_the_request_lines_and_json():
    short = short_prompt([("remember", "easy"), ("analyze", "hard")])
    full = [{"role": "user", "content": "<excerpt>\nx\n</excerpt>\n\nWrite 1 question about this "
             "excerpt, in this order:\n1. bloom: apply (use the idea), difficulty: medium"}]
    by_json = [{"role": "user", "content": 'Slots: [{"bloom": "apply", "difficulty": "medium"}]'}]
    none = [{"role": "user", "content": "Write questions about remember and understand."}]

    assert check.requested_slots(short) == [("remember", "easy"), ("analyze", "hard")]
    assert check.requested_slots(full) == [("apply", "medium")]
    assert check.requested_slots(by_json) == [("apply", "medium")]
    assert check.requested_slots(none) == []


def test_an_excerpt_line_naming_a_level_and_a_difficulty_is_not_a_slot():
    # PASSAGE has "It is easy to understand ..."; train row 188 failed on such a line.
    report = check.check_row(record(slots=[("understand", "medium")]), ChatMLRenderer(), 4096)

    assert report.ok, report.errors
    assert check.requested_slots(record()["prompt"]) == [("remember", "easy")]


@pytest.mark.parametrize(
    "mutate, expected",
    [
        (lambda r: r["completion"][0].update(content=json.dumps({"items": [
            {k: item()[k] for k in ("bloom", "difficulty", "evidence", "stem", "correct_answer",
                                     "distractors", "rationale")}]})), "not in FIELD_ORDER"),
        (lambda r: r["completion"][0].update(content=json.dumps({"items": [
            item(evidence="Invented sentence that is nowhere in the passage.")]})),
         "evidence is not an exact copy"),
        (lambda r: r["completion"][0].update(content=json.dumps({"items": [item(
            stem="คลอโรฟิลล์ดูดกลืนแสงสีใดเป็นหลัก", correct_answer="แสงสีแดงและสีน้ำเงิน",
            distractors=["แสงสีเขียวเท่านั้น", "แสงอินฟราเรด", "แสงอัลตราไวโอเลต"],
            rationale="บทเรียนบอกว่าคลอโรฟิลล์ดูดกลืนแสงสีแดงและสีน้ำเงิน")]}, ensure_ascii=False)),
         "fails the language check"),
        (lambda r: r["prompt"][0].update(content="OLD PROMPT r3: write questions."),
         "not what qgen.prompts.generation_messages"),
        (lambda r: r.update(prompt_version="r3-00000000"), "prompt_version 'r3-00000000'"),
    ],
)
def test_rows_must_match_what_the_app_serves(mutate, expected):
    row = record()
    mutate(row)

    report = check.check_row(row, ChatMLRenderer(), 4096)

    assert any(expected in e for e in report.errors), report.errors


def test_check_file_reports_bad_json_lines(tmp_path):
    path = write_jsonl(tmp_path / "train.jsonl", [record(), record(passage_id="p2")], extra_lines=["{not json"])

    report = check.check_file(path, ChatMLRenderer(), 4096)

    assert len(report.rows) == 3
    assert report.n_failed == 1
    assert report.rows[2].line_no == 3 and "invalid JSON" in report.rows[2].errors[0]
    assert report.passage_ids == {"sciq-train-1", "p2"}
    assert len(report.lengths("total")) == 2


def test_split_overlap_finds_shared_passages(tmp_path):
    renderer = ChatMLRenderer()
    train = check.check_file(write_jsonl(tmp_path / "t.jsonl", [record(passage_id="a"), record(passage_id="b")]), renderer, 4096)
    val = check.check_file(write_jsonl(tmp_path / "v.jsonl", [record(passage_id="b")]), renderer, 4096)

    assert check.split_overlap(train, val) == {"b"}


def test_split_overlap_finds_one_document_in_both_splits(tmp_path):
    renderer = ChatMLRenderer()
    train = check.check_file(write_jsonl(tmp_path / "t.jsonl", [
        record(passage_id="th-1#0", split_group="th-1")]), renderer, 4096)
    val = check.check_file(write_jsonl(tmp_path / "v.jsonl", [
        record(passage_id="th-1#1", split_group="th-1")]), renderer, 4096)

    assert check.split_overlap(train, val) == {"th-1"}


def test_length_stats_and_histogram():
    stats = check.length_stats(list(range(1, 101)))

    assert (stats["n"], stats["total"], stats["min"], stats["max"]) == (100, 5050, 1, 100)
    assert (stats["p50"], stats["p90"], stats["p99"]) == (50, 90, 99)
    assert check.length_stats([]) == {"n": 0, "total": 0}
    assert check.length_histogram([10, 600, 5000], edges=(512, 1024)) == {"<=512": 1, "<=1024": 1, ">1024": 1}


@pytest.mark.parametrize(
    "template, kind",
    [
        ("{{ .Prompt }}", "go-prompt-only"),
        ("{{ if .System }}{{ .System }}{{ end }}{{ .Prompt }}{{ .Response }}", "go-legacy"),
        ("{{- range .Messages }}{{ .Content }}{{ end }}", "go-messages"),
        ("{%- for m in messages %}{{ m.content }}{% endfor %}", "jinja"),
        ("", "empty"),
    ],
)
def test_classify_template(template, kind):
    assert check.classify_template(template) == kind


def show_transport(template, source="none", capabilities=("completion",), parameters=None):
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/show"
        assert json.loads(request.content) == {"model": "hf.co/typhoon-ai/typhoon2.5-qwen3-4b-gguf:Q4_K_M"}
        return httpx.Response(200, json={
            "template": template, "template_source": source,
            "capabilities": list(capabilities), "parameters": parameters,
        })

    return httpx.MockTransport(handler)


def test_prompt_only_ollama_template_needs_the_live_check():
    info = check.fetch_ollama_template("typhoon", transport=show_transport("{{ .Prompt }}"), ollama_exe=None)
    sample = check.sample_conversation("abcd")

    comparison = check.compare_templates(ChatMLRenderer(), info, sample)

    assert info.model == "hf.co/typhoon-ai/typhoon2.5-qwen3-4b-gguf:Q4_K_M"
    assert comparison.verdict == "unverified" and comparison.kind == "go-prompt-only"
    assert comparison.ollama_render == sample[-1]["content"]
    assert comparison.hf_render.startswith("<|im_start|>system\n[abcd]")
    text = " ".join(comparison.findings)
    assert "would send only the last user message" in text
    assert "only the live check shows" in text
    assert "no `<think>` handling" in text
    assert "no stop parameters" in text


def test_identical_jinja_template_is_a_match():
    renderer = ChatMLRenderer()
    info = check.OllamaTemplateInfo(model="m", template=renderer.chat_template, template_source="gguf_chat_template")

    comparison = check.compare_templates(renderer, info, check.sample_conversation("x"))

    assert comparison.verdict == "match"
    assert comparison.ollama_render == comparison.hf_render


def test_fetch_falls_back_to_the_cli_when_the_api_is_down(monkeypatch):
    def refuse(request):
        raise httpx.ConnectError("refused", request=request)

    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)

        class Done:
            stdout = "{{ .Prompt }}\n"

        return Done()

    monkeypatch.setattr(check.subprocess, "run", fake_run)
    info = check.fetch_ollama_template("typhoon", transport=httpx.MockTransport(refuse), ollama_exe="ollama")

    assert info.via == "cli" and info.template == "{{ .Prompt }}"
    assert calls == [["ollama", "show", "--template", "hf.co/typhoon-ai/typhoon2.5-qwen3-4b-gguf:Q4_K_M"]]


def live_transport(chat_count, raw_count, chat_text, raw_text, seen):
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append((request.url.path, body))
        if request.url.path == "/api/chat":
            return httpx.Response(200, json={"message": {"content": chat_text}, "prompt_eval_count": chat_count})
        return httpx.Response(200, json={"response": raw_text, "prompt_eval_count": raw_count})

    return httpx.MockTransport(handler)


def test_live_check_matches_when_counts_and_outputs_agree():
    renderer, sample, seen = ChatMLRenderer(), check.sample_conversation("n1"), []
    hf_count = len(renderer.token_ids(sample, add_generation_prompt=True))

    live = check.live_render_check("m", sample, renderer, transport=live_transport(hf_count, 3, '{"items"', '{"items"', seen))

    assert live.verdict == "match"
    assert live.hf_user_only_tokens is None  # the fake renderer can't count plain text
    chat_body, raw_body = seen[0][1], seen[1][1]
    assert chat_body["messages"] == sample and chat_body["options"]["temperature"] == 0
    assert raw_body["raw"] is True and raw_body["prompt"] == renderer.render(sample, add_generation_prompt=True)
    assert chat_body["keep_alive"] == raw_body["keep_alive"] == check.LIVE_KEEP_ALIVE


def test_live_check_mismatch_when_ollama_sees_fewer_tokens():
    renderer, sample = ChatMLRenderer(), check.sample_conversation("n2")
    hf_count = len(renderer.token_ids(sample, add_generation_prompt=True))

    live = check.live_render_check("m", sample, renderer, transport=live_transport(hf_count - 9, hf_count, "a", "a", []))

    assert live.verdict == "mismatch"


def test_live_check_same_length_but_different_output_is_a_length_match():
    renderer, sample = ChatMLRenderer(), check.sample_conversation("n3")
    hf_count = len(renderer.token_ids(sample, add_generation_prompt=True))

    live = check.live_render_check("m", sample, renderer, transport=live_transport(hf_count, hf_count, "a", "b", []))

    assert live.verdict == "length-match"


def test_report_covers_every_model_with_both_verdicts(tmp_path):
    renderer = ChatMLRenderer()
    sample = check.sample_conversation("r")
    hf_count = len(renderer.token_ids(sample, add_generation_prompt=True))
    broken = check.OllamaTemplateInfo(model="typhoon", template="{{ .Prompt }}")
    fixed = check.OllamaTemplateInfo(model="typhoon-chatml", template="{{ .System }} <|im_start|>system {{ range .Messages }}")
    checks = [
        check.ModelCheck(broken, check.compare_templates(renderer, broken, sample), live=check.LiveCheck(hf_count, 40, 40, hf_count, "x", "y")),
        check.ModelCheck(fixed, check.compare_templates(renderer, fixed, sample), live=check.LiveCheck(hf_count, 40, hf_count, 3, "z", "z")),
    ]
    out = tmp_path / "reports" / "chat_template.md"

    check.write_template_report(out, base="b", renderer=renderer, checks=checks)

    text = out.read_text(encoding="utf-8")
    assert "| `typhoon` | `go-prompt-only` | unverified | **mismatch** |" in text
    assert "| `typhoon-chatml` | `go-messages` | unverified | **match** |" in text
    assert "would send only the last user message" in text
    assert "| Bare last user message (what `{{ .Prompt }}` would send) | 40 | |" in text
    assert "renders `.System` as its own `<|im_start|>system` turn" in text
    assert "**Conclusion:** Ollama does NOT send the training prompt: it sent only the bare user message" in text
    assert f"**Conclusion:** Ollama sends the training prompt: {hf_count} prompt tokens" in text
    assert [c.verdict for c in checks] == ["mismatch", "match"]


def test_main_compares_several_models_and_can_require_a_match(tmp_path, monkeypatch, capsys):
    templates = {"typhoon": "{{ .Prompt }}", "good": ChatMLRenderer.chat_template}
    monkeypatch.setattr(check, "fetch_ollama_template", lambda model, **kw: check.OllamaTemplateInfo(
        model=model, template=templates[model], template_source="gguf_chat_template"))
    factory = lambda base, revision: ChatMLRenderer()  # noqa: E731
    report = tmp_path / "chat_template.md"
    common = ["--template-only", "--report", str(report)]

    assert check.main([*common, "--ollama-model", "typhoon", "--ollama-model", "good"], renderer_factory=factory) == 0
    assert "`typhoon`" in report.read_text(encoding="utf-8") and "`good`" in report.read_text(encoding="utf-8")
    assert check.main([*common, "--ollama-model", "good", "--require-template-match"], renderer_factory=factory) == 0
    assert check.main([*common, "--ollama-model", "typhoon", "--require-template-match"], renderer_factory=factory) == 1


def test_require_template_match_retries_a_length_match_once(tmp_path, monkeypatch):
    monkeypatch.setattr(check, "fetch_ollama_template", lambda model, **kw: check.OllamaTemplateInfo(
        model=model, template="{{ .Prompt }}"))
    verdicts = []

    def fake_live(model, sample, renderer, **kw):
        outputs = {"length-match": ("a", "b"), "match": ("a", "a")}[verdicts.pop(0)]
        count = len(renderer.token_ids(sample, add_generation_prompt=True))
        return check.LiveCheck(count, None, count, count, *outputs)

    monkeypatch.setattr(check, "live_render_check", fake_live)
    factory = lambda base, revision: ChatMLRenderer()  # noqa: E731
    argv = ["--template-only", "--no-report", "--live-ollama", "--require-template-match"]

    verdicts[:] = ["length-match", "match"]
    assert check.main(argv, renderer_factory=factory) == 0
    verdicts[:] = ["length-match", "length-match"]
    assert check.main(argv, renderer_factory=factory) == 1


def test_the_live_sample_is_a_real_short_prompt_with_a_nonce():
    sample = check.sample_conversation("n0")

    assert sample[0]["content"].startswith("[n0] ")
    assert "<excerpt>" in sample[1]["content"] and check.requested_slots(sample) == [
        ("remember", "easy"), ("understand", "medium")]
    row_prompt = record()["prompt"]
    assert check.sample_conversation("n1", row_prompt)[1] == row_prompt[1]


def test_main_exit_status_follows_the_data(tmp_path, capsys):
    good = write_jsonl(tmp_path / "train.jsonl", [record(passage_id="a")])
    val = write_jsonl(tmp_path / "val.jsonl", [record(passage_id="b")])
    bad = write_jsonl(tmp_path / "bad.jsonl", [record(passage_id="a", items=[])])
    factory = lambda base, revision: ChatMLRenderer()  # noqa: E731
    common = ["--ollama-model", "none", "--stats-out", str(tmp_path / "stats.json"), "--allow-not-ready"]

    assert check.main(["--train", str(good), "--val", str(val), *common], renderer_factory=factory) == 0
    stats = json.loads((tmp_path / "stats.json").read_text(encoding="utf-8"))
    assert stats["train"]["total"]["n"] == 1 and stats["tokens_per_epoch_all_files"] > 0
    assert check.main(["--train", str(bad), *common], renderer_factory=factory) == 1
    assert check.main(["--train", str(good), "--val", str(good), *common], renderer_factory=factory) == 1
    assert "passages or split groups in both train and val: 1" in capsys.readouterr().out


def test_main_refuses_a_set_without_enough_thai_rows(tmp_path, capsys):
    train = write_jsonl(tmp_path / "train.jsonl", [record(passage_id="a")])
    val = write_jsonl(tmp_path / "val.jsonl", [record(passage_id="b")])
    factory = lambda base, revision: ChatMLRenderer()  # noqa: E731

    assert check.main(["--train", str(train), "--val", str(val), "--ollama-model", "none"],
                      renderer_factory=factory) == 1
    out = capsys.readouterr().out
    assert "NOT READY: 0 Thai train rows" in out and out.rstrip().endswith("FAILED")


# ---- training/runpod/launch.py (the RunPod kit's only network code; tested here with a fake API) ----

LAUNCH = Path(__file__).resolve().parents[2] / "training" / "runpod" / "launch.py"
_launch_spec = importlib.util.spec_from_file_location("runpod_launch", LAUNCH)
launch = importlib.util.module_from_spec(_launch_spec)
sys.modules["runpod_launch"] = launch
_launch_spec.loader.exec_module(launch)

FAKE_KEY = "rpa_TESTKEY_never_printed"
PUBLIC_KEY = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIFakeKeyForTests user@example"


def refusing_transport():
    def handler(request):
        raise AssertionError(f"dry run sent {request.method} {request.url}")

    return httpx.MockTransport(handler)


def test_create_body_defaults_match_the_runbook():
    body = launch.build_create_body(gpu_id=launch.resolve_gpu("a100"), public_key=PUBLIC_KEY)

    assert body["cloud"] == "COMMUNITY"
    assert body["gpu"] == {"id": "NVIDIA A100 80GB PCIe", "count": 1, "minCudaVersion": "12.8"}
    assert body["image"].startswith("runpod/pytorch:")
    assert "22/tcp" in body["ports"]
    assert body["env"]["PUBLIC_KEY"] == PUBLIC_KEY
    assert body["mounts"] == {"persistent": {"size": launch.DEFAULT_VOLUME_GB, "path": "/workspace"}}
    assert body["disk"] == launch.DEFAULT_CONTAINER_DISK_GB


def test_dry_run_prints_the_request_but_never_the_key(monkeypatch, capsys):
    monkeypatch.setenv("RUNPOD_API_KEY", FAKE_KEY)
    monkeypatch.setenv("PUBLIC_KEY", PUBLIC_KEY)

    status = launch.main(["--dry-run", "create", "--gpu", "a100", "--gpu", "4090"], transport=refusing_transport())

    out = capsys.readouterr().out
    assert status == 0
    assert "POST https://api.runpod.io/v2/pods" in out
    assert FAKE_KEY not in out and "user@example" not in out
    assert '"NVIDIA A100 80GB PCIe"' in out and "NVIDIA GeForce RTX 4090" in out


def test_create_falls_back_to_the_next_gpu_on_no_capacity(monkeypatch, capsys):
    monkeypatch.setenv("RUNPOD_API_KEY", FAKE_KEY)
    monkeypatch.setenv("PUBLIC_KEY", PUBLIC_KEY)
    seen = []

    def handler(request):
        body = json.loads(request.content)
        seen.append((request.headers["Authorization"], body["gpu"]["id"]))
        if body["gpu"]["id"] == "NVIDIA A100 80GB PCIe":
            return httpx.Response(400, json={"title": "Bad Request", "status": 400, "detail": "no capacity"})
        return httpx.Response(201, json={"id": "pod1", "status": "PROVISIONING", "gpu": body["gpu"], "ssh": None})

    status = launch.main(["create", "--gpu", "a100", "--gpu", "h100"], transport=httpx.MockTransport(handler))

    assert status == 0
    assert seen == [(f"Bearer {FAKE_KEY}", "NVIDIA A100 80GB PCIe"), (f"Bearer {FAKE_KEY}", "NVIDIA H100 80GB HBM3")]
    assert "created pod1" in capsys.readouterr().out


def test_create_stops_on_a_schema_error(monkeypatch):
    monkeypatch.setenv("RUNPOD_API_KEY", FAKE_KEY)
    monkeypatch.setenv("PUBLIC_KEY", PUBLIC_KEY)
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(422, json={"title": "Unprocessable", "status": 422, "detail": "bad", "errors": ["$.x"]})

    assert launch.main(["create", "--gpu", "a100", "--gpu", "h100"], transport=httpx.MockTransport(handler)) == 1
    assert len(calls) == 1


def test_get_shows_scp_details_and_terminate_needs_the_id(monkeypatch, capsys):
    monkeypatch.setenv("RUNPOD_API_KEY", FAKE_KEY)
    pod = {"id": "pod1", "name": "qgen-lora", "status": "RUNNING", "gpu": {"id": "NVIDIA A100 80GB PCIe"},
           "cost": 1.19, "cloud": "COMMUNITY", "dataCenterId": "EU-RO-1",
           "ssh": {"proxy": None, "direct": {"host": "1.2.3.4", "port": 40022, "username": "root",
                                             "command": "ssh root@1.2.3.4 -p 40022"}}}
    methods = []

    def handler(request):
        methods.append(request.method)
        return httpx.Response(200, json=pod) if request.method == "GET" else httpx.Response(204)

    transport = httpx.MockTransport(handler)
    assert launch.main(["get", "pod1"], transport=transport) == 0
    assert "scp -P 40022 <file> root@1.2.3.4:/workspace/" in capsys.readouterr().out
    monkeypatch.setattr("builtins.input", lambda prompt: "wrong")
    assert launch.main(["terminate", "pod1"], transport=transport) == 2
    assert launch.main(["terminate", "pod1", "--yes"], transport=transport) == 0
    assert methods == ["GET", "DELETE"]


def test_api_key_comes_from_env_or_dotenv(tmp_path):
    dotenv = tmp_path / ".env"
    dotenv.write_text("OTHER=1\nRUNPOD_API_KEY='from-dotenv'\n", encoding="utf-8")

    assert launch.read_api_key({"RUNPOD_API_KEY": "from-env"}, dotenv) == "from-env"
    assert launch.read_api_key({}, dotenv) == "from-dotenv"
    assert launch.read_api_key({}, tmp_path / "missing.env") is None


def test_missing_key_refuses_to_send(monkeypatch):
    monkeypatch.delenv("RUNPOD_API_KEY", raising=False)
    monkeypatch.setattr(launch, "read_api_key", lambda: None)

    assert launch.main(["list"], transport=refusing_transport()) == 2
