"""
Tests of evaluation/reference_overlap.py on tiny hand-made fixtures (no SciQ text, no network, no
model server).
"""

from __future__ import annotations

import importlib.util
import json
import math
import re
import sys
from pathlib import Path

import httpx
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "reference_overlap.py"


def _load_module():
    """
    Loads the script under test.

    @return the script loaded as a module (evaluation/ is not a package)
    """
    spec = importlib.util.spec_from_file_location("reference_overlap", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["reference_overlap"] = module
    spec.loader.exec_module(module)
    return module


ro = _load_module()


# --- BLEU-3 --------------------------------------------------------------------------------


def test_bleu3_hand_computed_with_clipping_and_brevity_penalty():
    # Candidate "the cat the cat sat" (c = 5) against "the cat sat on a mat" (r = 6).
    # Unigrams: the x2, cat x2, sat x1; the reference holds each once -> clipped 3 of 5.
    # Bigrams: "the cat" x2 (clipped to 1), "cat the" (0), "cat sat" (1) -> 2 of 4.
    # Trigrams: "the cat the" (0), "cat the cat" (0), "the cat sat" (1) -> 1 of 3.
    # BP = exp(1 - 6/5) = exp(-0.2); BLEU-3 = BP * (3/5 * 2/4 * 1/3)^(1/3) = BP * 0.1^(1/3).
    cand = "the cat the cat sat".split()
    ref = "the cat sat on a mat".split()
    stats = ro.bleu_stats(cand, [ref])
    assert stats.matches == (3, 2, 1)
    assert stats.totals == (5, 4, 3)
    assert (stats.cand_len, stats.ref_len) == (5, 6)
    bp = ro.brevity_penalty(5, 6)
    assert bp == pytest.approx(math.exp(-0.2))
    assert bp < 1
    expected = math.exp(-0.2) * 0.1 ** (1 / 3)
    assert ro.bleu_from_stats(stats) == pytest.approx(expected)
    assert expected == pytest.approx(0.38003, abs=1e-5)
    assert ro.bleu_n([cand], [[ref]]) == pytest.approx(expected)


def test_bleu_clipping_classic_unigram_example():
    stats = ro.bleu_stats("the the the the the the the".split(), ["the cat is on the mat".split()],
                          max_n=1)
    assert stats.matches == (2,) and stats.totals == (7,)
    assert ro.brevity_penalty(7, 6) == 1.0


def test_bleu_multi_reference_clips_by_the_best_reference_and_closest_length():
    cand = "a a b".split()
    stats = ro.bleu_stats(cand, ["a b c d".split(), "a a".split()], max_n=1)
    assert stats.matches == (3,)  # "a" twice allowed by the second reference
    assert stats.ref_len == 2  # |3-2| = 1 beats |3-4| = 1 on the tie by being shorter
    assert ro.bleu_stats("x".split(), ["a b".split()], max_n=1).matches == (0,)


def test_bleu_zero_precision_and_empty_candidate():
    assert ro.bleu_n([["x", "y", "z"]], [[["a", "b", "c"]]]) == 0.0
    assert ro.brevity_penalty(0, 3) == 0.0


def test_bleu_n_is_corpus_level():
    cands = ["the cat sat".split(), "a dog ran far".split()]
    refs = [["the cat sat down".split()], ["a dog ran far".split()]]
    total = ro.bleu_stats(cands[0], refs[0]) + ro.bleu_stats(cands[1], refs[1])
    assert total.cand_len == 7 and total.ref_len == 8
    assert ro.bleu_n(cands, refs) == pytest.approx(ro.bleu_from_stats(total))
    with pytest.raises(ValueError):
        ro.bleu_n([], [])


# --- ROUGE ----------------------------------------------------------------------------------


def test_rouge_l_by_lcs():
    scorer = ro.make_rouge_scorer("en")
    # LCS of "the cat sat on the mat" and "the cat on the mat" is 5 words.
    score = scorer.score("the cat sat on the mat", "the cat on the mat")["rougeL"]
    assert score.precision == pytest.approx(5 / 5)
    assert score.recall == pytest.approx(5 / 6)
    assert score.fmeasure == pytest.approx(2 * 1 * (5 / 6) / (1 + 5 / 6))


def test_rouge_n_f1_matches_the_standard_formula():
    scorer = ro.make_rouge_scorer("en")
    # ROUGE-2 F1 = 2 * O_2 / (|G_2(C)| + |G_2(R)|): candidate bigrams 4, reference bigrams 5,
    # overlap 2 ("the cat", "cat sat").
    score = scorer.score("the cat sat on a mat", "the cat the cat sat")["rouge2"]
    assert score.fmeasure == pytest.approx(2 * 2 / (4 + 5))


def test_rouge_max_over_references():
    scorer = ro.make_rouge_scorer("en")
    refs = ["completely different words here", "the cat on the mat"]
    best = ro.rouge_max(scorer, "the cat on the mat", refs)
    assert best["rouge1"] == pytest.approx(1.0)
    assert best["rougeL"] == pytest.approx(1.0)
    only_first = ro.rouge_max(scorer, "the cat on the mat", refs[:1])
    assert only_first["rouge1"] == 0.0


def test_thai_tokenizer_path_counts_thai_words():
    thai = "แมวนั่งบนเสื่อ"
    tokens = ro.words(thai, "th")
    assert len(tokens) >= 3 and "".join(tokens) == thai
    scorer_th = ro.make_rouge_scorer("th")
    assert scorer_th.score(thai, thai)["rouge1"].fmeasure == pytest.approx(1.0)
    partial = scorer_th.score(thai, "แมวนั่ง")["rouge1"]
    assert 0 < partial.fmeasure < 1
    # The default rouge-score tokenizer drops every Thai character: nothing would match.
    assert ro.make_rouge_scorer("en").score(thai, thai)["rouge1"].fmeasure == 0.0
    score, signature = ro.sacrebleu_corpus([thai], [[thai]], "th")
    assert score == pytest.approx(100.0) and "tok:none" in signature
    with pytest.raises(ValueError):
        ro.make_rouge_scorer("fr")


# --- fetch: grouping, decontamination, sample -----------------------------------------------


def _rows():
    return [
        {"support": "Plants make sugar from light.", "question": "What do plants make?"},
        {"support": "Plants make sugar from light.", "question": "From what do plants make sugar?"},
        {"support": "", "question": "An orphan question?"},
        {"support": "  Water boils at one hundred degrees.  ", "question": "When does water boil?"},
        {"support": "Iron rusts in wet air over many days.", "question": "What rusts?"},
    ]


def test_group_passages_merges_identical_supports_and_drops_empty_ones():
    passages, empty = ro.group_passages(_rows())
    assert empty == 1
    assert [len(p.references) for p in passages] == [2, 1, 1]
    assert passages[1].text == "Water boils at one hundred degrees."
    assert len({p.id for p in passages}) == 3
    assert all(re.fullmatch(r"sciq-[0-9a-f]{12}", p.id) for p in passages)


def test_decontamination_exact_and_fuzzy():
    passages, _ = ro.group_passages(_rows())
    train = [
        "PLANTS make sugar, from light!",  # normalised exact match
        "Water boils at one hundred degrees C.",  # fuzzy prefix match only
        "",  # ignored
        "Something unrelated about volcanoes and rocks.",
    ]
    overlap = ro.drop_train_overlap(passages, train)
    assert (overlap.exact, overlap.fuzzy) == (1, 1)
    assert [p.text for p in overlap.clean] == ["Iron rusts in wet air over many days."]
    assert ro.drop_train_overlap(passages, []).clean == passages


def test_sample_is_seeded_and_prefix_stable():
    passages = [ro.Passage(f"sciq-{i:012x}", f"text {i}", ["q"]) for i in range(50)]
    a = ro.shuffled_ids(passages, 0)
    assert a == ro.shuffled_ids(list(reversed(passages)), 0)
    assert a != ro.shuffled_ids(passages, 1)
    assert sorted(a) == sorted(p.id for p in passages)


# --- bootstrap ------------------------------------------------------------------------------


def test_bootstrap_is_deterministic_with_a_seed():
    values = [0.1, 0.4, 0.35, 0.8, 0.5, 0.2, 0.9, 0.05]

    def mean(idx):
        return sum(values[i] for i in idx) / len(idx)

    first = ro.bootstrap_ci(len(values), mean, resamples=1000, seed=0)
    assert first == ro.bootstrap_ci(len(values), mean, resamples=1000, seed=0)
    assert first != ro.bootstrap_ci(len(values), mean, resamples=1000, seed=1)
    low, high = first
    assert low <= mean(range(len(values))) <= high
    assert ro.bootstrap_ci(3, lambda idx: 7.0, resamples=50) == (7.0, 7.0)
    with pytest.raises(ValueError):
        ro.bootstrap_ci(0, mean)


# --- score and report run offline from cached generations -----------------------------------


def _fixture_dirs(tmp_path, monkeypatch):
    """
    Writes a three-passage cache and cached generations for two setups, with no SciQ text.

    @param tmp_path the test's temporary folder
    @param monkeypatch pytest's monkeypatch, used to point the cache and run folders there
    @return the passages, the cache folder and the run folder
    """
    cache, runs = tmp_path / "cache", tmp_path / "runs"
    monkeypatch.setenv(ro.CACHE_ENV, str(cache))
    monkeypatch.setenv(ro.RUNS_ENV, str(runs))
    passages = [
        ro.Passage("sciq-000000000001", "Plants make sugar from light in their leaves.",
                   ["What do plants make from light?", "Where do plants make sugar?"]),
        ro.Passage("sciq-000000000002", "Water boils at one hundred degrees at sea level.",
                   ["At what temperature does water boil at sea level?"]),
        ro.Passage("sciq-000000000003", "Iron rusts when it meets water and oxygen.",
                   ["What does iron need to rust?"]),
    ]
    ro.write_json(cache / ro.PASSAGES_FILE, {
        "counts": {"revision": ro.SCIQ_REVISION, "test_rows": 4, "train_rows": 10,
                   "empty_support_rows": 0, "test_passages": 3, "dropped_exact": 0,
                   "dropped_fuzzy": 0, "clean_passages": 3, "clean_references": 4,
                   "references_per_passage": {"1": 2, "2": 1}, "sample_n": 3, "sample_seed": 0,
                   "sample_references": 4, "fuzzy_rule": "rapidfuzz ratio >= 90"},
        "passages": [{"id": p.id, "text": p.text, "references": p.references} for p in passages],
    })
    ro.write_json(cache / ro.SAMPLE_FILE, {"n": 3, "seed": 0, "ids": [p.id for p in passages]})
    stems = {"typhoon-full": ["What do plants make from light?",
                              "At what temperature does water boil?",
                              "Iron rusts when it meets water and oxygen."],
             "qwen-full": ["Which gas do leaves release?", "Why is the sea salty?", None]}
    for key, texts in stems.items():
        for p, stem in zip(passages, texts):
            record = ({"id": p.id, "setup": key, "status": "no_item", "seconds": 1.0}
                      if stem is None else
                      {"id": p.id, "setup": key, "status": "done", "stem": stem,
                       "options": ["a", "b", "c", "d"], "answer_indices": [0],
                       "passed": True, "seconds": 2.0})
            ro.write_json(runs / key / f"{p.id}.json", record)
    ro.write_json(runs / ro.SETUPS_FILE, {
        "typhoon-full": {"status": "run", "seed": 0, "verifier": "typhoon", "repair_rounds": 1},
        "qwen-full": {"status": "run", "seed": 0, "verifier": "typhoon", "repair_rounds": 1},
        "sft-short": {"status": "skipped", "missing_models": ["qgen-typhoon-sft"]},
    })
    return passages, cache, runs


def test_score_and_report_run_offline_from_cached_generations(tmp_path, monkeypatch):
    passages, _, runs = _fixture_dirs(tmp_path, monkeypatch)
    import socket

    def no_network(*args, **kwargs):
        raise AssertionError("score must not touch the network")

    monkeypatch.setattr(socket, "create_connection", no_network)
    assert ro.main(["score", "--n", "3", "--resamples", "200"]) == 0
    scores = json.loads((runs / ro.SCORES_FILE).read_text(encoding="utf-8"))
    typhoon = scores["setups"]["typhoon-full"]
    assert typhoon["n"] == 3 and typhoon["passed"] == 3
    assert typhoon["metrics"]["rouge1"]["value"] > scores["setups"]["qwen-full"]["metrics"][
        "rouge1"]["value"]
    assert scores["setups"]["qwen-full"]["n"] == 2
    assert scores["setups"]["qwen-full"]["no_item"] == 1
    assert "bertscore" not in typhoon["metrics"]
    assert scores["sacrebleu_signature"].startswith("nrefs:var")
    for m in typhoon["metrics"].values():
        assert m["ci"][0] <= m["value"] + 1e-9 and m["value"] <= m["ci"][1] + 1e-9
    # The copied third stem raises the copy figure above the references'.
    assert typhoon["copy"]["copied_share"] == pytest.approx(100 / 3)
    assert scores["reference_copy"]["n"] == 4

    out = tmp_path / "report.md"
    assert ro.main(["report", "--out", str(out)]) == 0
    text = out.read_text(encoding="utf-8")
    assert "Secondary metric" in text
    assert "## Limitations" in text and "not run" in text
    assert "skipped: model not available (qgen-typhoon-sft)" in text
    assert "nrefs:var" in text
    assert "report --out <path>" in text
    for p in passages:  # no passage or reference text in the report
        assert p.text not in text
        for ref in p.references:
            assert ref not in text
    assert str(tmp_path) not in text


def test_score_without_generations_fails(tmp_path, monkeypatch):
    _, _, runs = _fixture_dirs(tmp_path, monkeypatch)
    for key in ("typhoon-full", "qwen-full"):
        for f in (runs / key).iterdir():
            f.unlink()
    assert ro.main(["score", "--n", "3", "--resamples", "10"]) == 1


def test_load_sample_rejects_n_beyond_the_sample(tmp_path, monkeypatch):
    _fixture_dirs(tmp_path, monkeypatch)
    assert len(ro.load_sample(2)) == 2
    with pytest.raises(ValueError):
        ro.load_sample(4)


# --- generation request and command log -----------------------------------------------------


def test_available_models_sends_the_gateway_token_to_a_remote_server(monkeypatch):
    from qgen import remote

    token = "tok-" + "r" * 40
    url = "https://pod789-8080.proxy.runpod.net"
    monkeypatch.setenv(remote.URL_ENV, url)
    monkeypatch.setenv(remote.TOKEN_ENV, token)
    monkeypatch.delenv(remote.FALLBACK_ENV, raising=False)
    seen = []
    real_fetch = remote.fetch_tags

    def handler(request):
        seen.append(request)
        if request.headers.get("Authorization") != f"Bearer {token}":
            return httpx.Response(401)
        return httpx.Response(200, json={"models": [{"name": "typhoon:latest"}, {"model": "x:1"}]})

    def fetch(binding, **kwargs):
        return real_fetch(binding, transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(remote, "fetch_tags", fetch)
    assert ro.available_models(url) == {"typhoon:latest", "typhoon", "x:1"}
    assert seen and seen[0].headers["Authorization"] == f"Bearer {token}"
    assert seen[0].url.host == "pod789-8080.proxy.runpod.net"


def test_available_models_sends_no_token_to_a_local_server(monkeypatch):
    from qgen import remote

    monkeypatch.setenv(remote.URL_ENV, "http://127.0.0.1:11434")
    monkeypatch.setenv(remote.TOKEN_ENV, "tok-" + "r" * 40)
    seen = []
    real_fetch = remote.fetch_tags

    def fetch(binding, **kwargs):
        def handler(request):
            seen.append(request)
            return httpx.Response(200, json={"models": []})

        return real_fetch(binding, transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(remote, "fetch_tags", fetch)
    assert ro.available_models("http://127.0.0.1:11434") == set()
    assert seen and "Authorization" not in seen[0].headers


def test_job_request_is_one_single_answer_english_question_with_forms_off():
    args = ro.parse_args(["generate", "--setups", "sft-short"])
    setup = {s.key: s for s in ro.SETUPS}["sft-short"]
    request = ro.job_request(setup, "sciq-000000000001", args)
    assert request["n_items"] == 1 and request["types"] == ["single"]
    assert request["forms"] is False and request["question_lang"] == "en"
    assert (request["generator"], request["style"]) == ("qgen-typhoon-sft", "short")
    assert request["seed"] == 0 and request["verifier"] == "typhoon"
    none = ro.job_request(setup, "x", ro.parse_args(["generate", "--verifier", "none"]))
    assert none["verifier"] is None


def test_public_command_hides_paths():
    line = ro.public_command(["fetch", "--train-parquet", "C:/data/train.parquet", "--n", "100"])
    assert line.endswith("fetch --train-parquet <path> --n 100")


def test_revision_matches_the_training_build_when_present():
    build = Path(__file__).resolve().parents[2] / "training" / "build_sciq.py"
    if not build.exists():
        pytest.skip("training/build_sciq.py is not in this tree")
    match = re.search(r'^SCIQ_REVISION = "([0-9a-f]+)"', build.read_text(encoding="utf-8"),
                      re.MULTILINE)
    assert match and match.group(1) == ro.SCIQ_REVISION


def test_score_with_bertscore_uses_rescaled_f1_per_passage(tmp_path, monkeypatch):
    _, _, runs = _fixture_dirs(tmp_path, monkeypatch)
    import types

    calls = {}

    def fake_score(cands, refs, *, model_type, lang, rescale_with_baseline, return_hash,
                   batch_size):
        calls.update(n=len(cands), model=model_type, rescale=rescale_with_baseline,
                     multi=all(isinstance(r, list) for r in refs))
        f1 = [0.5] * len(cands)
        return (f1, f1, f1), "fake-hash-rescaled"

    monkeypatch.setitem(sys.modules, "bert_score", types.SimpleNamespace(score=fake_score))
    assert ro.main(["score", "--n", "3", "--resamples", "50", "--bertscore"]) == 0
    scores = json.loads((runs / ro.SCORES_FILE).read_text(encoding="utf-8"))
    assert calls == {"n": 5, "model": "roberta-large", "rescale": True, "multi": True}
    bert = scores["setups"]["typhoon-full"]["metrics"]["bertscore"]
    assert bert["value"] == pytest.approx(50.0) and bert["ci"] == [50.0, 50.0]
    assert scores["bertscore"]["hash"] == "fake-hash-rescaled"
