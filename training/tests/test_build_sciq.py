"""
Tests for training/build_sciq.py on in-memory SciQ rows; no network and no GPU.
"""

from __future__ import annotations

import importlib.util
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from qgen.llm import LLMError, LLMResult
from qgen.schema import Bloom, Difficulty, GeneratedMCQ

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("build_sciq", ROOT / "training" / "build_sciq.py")
build_sciq = importlib.util.module_from_spec(_spec)
sys.modules["build_sciq"] = build_sciq
_spec.loader.exec_module(build_sciq)


def sciq_row(question, answer, distractors, support):
    return {"question": question, "correct_answer": answer, "distractor1": distractors[0],
            "distractor2": distractors[1], "distractor3": distractors[2], "support": support}


# The fixture rows below quote records of the SciQ dataset (allenai/sciq, CC BY-NC 3.0).
FERTILIZATION = sciq_row(
    "What is the process of the fusion of a sperm and an egg called?", "fertilization",
    ["stimulation", "sperm", "embryo"],
    "Fertilization The fusion of a sperm and an egg is a process called fertilization. This can "
    "occur either inside or outside the body of the female.",
)
MAGNETITE = sciq_row(
    "What is the name of the magnetic material found in lava?", "magnetite",
    ["meteorite", "hemoglobin", "magnemite"],
    "Magnetite is a magnetic mineral found in lava. The magnetite points to the magnetic north "
    "pole when it cools.",
)


def candidate_for(row, index=0):
    prepared = build_sciq.prepare_candidates([row])
    assert prepared.candidates, prepared.skipped
    candidate = prepared.candidates[0]
    candidate.row_index = index
    return candidate


class FakeClient:
    """Answers every chat with a fixed reply and records the requests."""

    def __init__(self, reply='{"bloom": "understand", "difficulty": "medium"}', *, fail=False):
        self.model = "fake-verifier"
        self.reply = reply
        self.fail = fail
        self.requests = []

    def chat(self, messages, *, schema=None, temperature=0.7, max_tokens=None, seed=None):
        self.requests.append({"messages": messages, "schema": schema, "temperature": temperature})
        if self.fail:
            raise LLMError("server down")
        return LLMResult(text=self.reply, model=self.model, wall_s=0.5, timings={"load_s": 0.0})


# --- sentence splitting -------------------------------------------------------------------------

def test_split_sentences_keeps_exact_offsets_and_skips_abbreviations():
    text = "Dr. Smith saw it, e.g. in 1998. J. Watson agreed!  Vitamin A is needed. Next one?"
    pieces = [text[s:e] for s, e in build_sciq.split_sentences(text)]
    assert pieces == ["Dr. Smith saw it, e.g. in 1998.", "J. Watson agreed!",
                      "Vitamin A is needed.", "Next one?"]


def test_split_sentences_separates_glued_headings_and_bullets():
    text = ("Cranial Nerves The nerves attached to the brain are the cranial nerves. "
            "Goals: • Describe receptors • Explain pain")
    pieces = [text[s:e] for s, e in build_sciq.split_sentences(text)]
    assert pieces == ["Cranial Nerves", "The nerves attached to the brain are the cranial nerves.",
                      "Goals:", "Describe receptors", "Explain pain"]


def test_split_sentences_peels_a_heading_with_a_subtitle():
    text = "Kidneys: The Main Osmoregulatory Organ The kidneys are a pair of organs."
    pieces = [text[s:e] for s, e in build_sciq.split_sentences(text)]
    assert pieces == ["Kidneys:", "The Main Osmoregulatory Organ", "The kidneys are a pair of organs."]


def test_split_sentences_separates_figure_labels_and_credits():
    text = ("Figure 23.30 Virtually all aquatic organisms depend on protists for food. "
            "(credit: modification of work by a photographer) (a) Positive charges move.")
    pieces = [text[s:e] for s, e in build_sciq.split_sentences(text)]
    assert pieces == ["Figure 23.30", "Virtually all aquatic organisms depend on protists for food.",
                      "(credit: modification of work by a photographer) (a) Positive charges move."]


def test_split_sentences_does_not_cut_type_a_or_vitamin_a():
    text = "Type A blood is common in Europe. Vitamin A helps vision."
    pieces = [text[s:e] for s, e in build_sciq.split_sentences(text)]
    assert pieces == ["Type A blood is common in Europe.", "Vitamin A helps vision."]


# --- evidence -----------------------------------------------------------------------------------

def test_find_evidence_exact_match_skips_glued_heading():
    passage = build_sciq.collapse_whitespace(FERTILIZATION["support"])
    match = build_sciq.find_evidence(passage, "fertilization", FERTILIZATION["question"])
    assert match.method == "exact"
    assert match.text == "The fusion of a sperm and an egg is a process called fertilization."
    assert passage[match.start:match.end] == match.text


def test_find_evidence_prefers_sentence_that_repeats_question_words():
    passage = ("Water boils at 100 degrees. Pure water at sea level boils at 100 degrees Celsius "
               "under standard pressure.")
    match = build_sciq.find_evidence(passage, "100 degrees",
                                     "At sea level, pure water boils at what temperature?")
    assert match.text.startswith("Pure water at sea level")


def test_find_evidence_is_word_bounded():
    passage = "Nuclear fusion powers the stars in the sky. Atoms that gain electrons are ions."
    match = build_sciq.find_evidence(passage, "ion", "What do atoms that gain electrons become?")
    assert match.text == "Atoms that gain electrons are ions."
    assert match.method == "fuzzy"


def test_find_evidence_drops_leading_article():
    passage = "The highest point of a transverse wave is called the crest of the wave."
    match = build_sciq.find_evidence(passage, "a crest", "What is the highest point called?")
    assert match.method == "exact_no_article"


def test_find_evidence_fuzzy_rejects_wrong_numbers_and_unsupported_answers():
    passage = "The car moved at a speed of 3.0 m/s on the flat road."
    assert build_sciq.find_evidence(passage, "3.5 m/s", "How fast did the car move?") is None
    assert build_sciq.find_evidence(passage, "photosynthesis", "What do plants do?") is None


def test_find_evidence_joins_the_neighbour_that_supports_the_question():
    passage = ("Primates include monkeys, apes and humans. These mammals are characterized by large "
               "brains and grasping hands with opposable thumbs.")
    question = "Which mammals are characterized by large brains and opposable thumbs?"
    match = build_sciq.find_evidence(passage, "primates", question)
    assert match.method == "exact+adjacent"
    assert match.text == passage and passage[match.start:match.end] == match.text


def test_find_evidence_skips_a_sentence_that_only_mentions_the_key():
    passage = "Primates include monkeys, apes and humans. Rivers carry sand to the sea every day."
    assert build_sciq.find_evidence(passage, "primates", "Which animals have opposable thumbs?") is None


def test_find_evidence_never_picks_a_question_or_an_option_list():
    passage = ("Which of the following statements about mollusks is false? a. Mollusks have a radula "
               "b. Mollusks are in the phylum Mollusca c. Snails are mollusks. "
               "Bivalves and gastropods are classes of the phylum Mollusca.")
    match = build_sciq.find_evidence(passage, "Mollusca", "Bivalvia and gastropoda are classes of what phylum?")
    assert match.text == "Bivalves and gastropods are classes of the phylum Mollusca."


def test_find_evidence_ignores_too_short_segments():
    passage = "Fertilization The egg and sperm meet in the tube."
    assert build_sciq.find_evidence(passage, "fertilization", "What is it called?") is None


# --- filtering ----------------------------------------------------------------------------------

def test_prepare_candidates_counts_every_skip_reason():
    rows = [
        MAGNETITE,
        sciq_row("Q empty support?", "x", ["a", "b", "c"], "   "),
        sciq_row("Which is a noble gas?", "neon", ["Neon", "oxygen", "iron"],
                 "Neon is a noble gas used in signs."),
        sciq_row("Which gas is used in signs?", "neon", ["none of the above", "oxygen", "iron"],
                 "Neon is a noble gas used in signs."),
        dict(MAGNETITE),
        sciq_row("What do plants make?", "sugar", ["salt", "iron", "oil"],
                 "Rocks are made of minerals. Some rocks are very old."),
    ]
    prepared = build_sciq.prepare_candidates(rows)
    assert prepared.total_rows == 6
    assert [c.row_index for c in prepared.candidates] == [0]
    assert prepared.skipped == {"empty_support": 1, "invalid_item": 1, "banned_option": 1,
                                "duplicate_question": 1, "no_evidence": 1}
    assert prepared.evidence_methods == {"exact": 1}


def test_prepare_candidates_groups_rows_sharing_a_support_paragraph():
    other = sciq_row("Where does the magnetite point when it cools?", "magnetic north pole",
                     ["south pole", "the equator", "the sun"], MAGNETITE["support"] + "  ")
    prepared = build_sciq.prepare_candidates([MAGNETITE, other])
    assert [c.passage_id for c in prepared.candidates] == ["sciq-train-0", "sciq-train-0"]


def test_prepare_candidates_drops_openstax_like_passages_by_default():
    row = sciq_row("Somatosensation refers to which sense?", "touch", ["sight", "smell", "taste"],
                   "36.2 | Somatosensation By the end of this section, you will be able to: "
                   "• Describe receptors. Somatosensation is also known as the sense of touch.")
    assert build_sciq.prepare_candidates([row], drop_openstax_like=False).candidates
    dropped = build_sciq.prepare_candidates([row])
    assert dropped.skipped == {"openstax_like": 1}


@pytest.mark.parametrize("marker", [
    "Example 3.5 Calculating Projectile Motion: Hot Rock Projectile",
    "as shown in Figure 3.40",
    "(credit: modification of work by NASA)",
    "Check Your Understanding",
])
def test_openstax_markers_without_parentheses_are_caught(marker):
    row = sciq_row("What do volcanoes eject?", "lava", ["smoke", "ash", "steam"],
                   f"{marker}. Very active volcanoes eject red-hot rocks and lava.")
    assert build_sciq.prepare_candidates([row]).skipped == {"openstax_like": 1}


def test_select_subset_is_seeded_bounded_and_stable_under_filter_changes():
    candidates = [SimpleNamespace(row_index=i) for i in range(50)]
    first = build_sciq.select_subset(candidates, 10, seed=3)
    assert first == build_sciq.select_subset(candidates, 10, seed=3)
    assert len({c.row_index for c in first}) == 10
    assert first != build_sciq.select_subset(candidates, 10, seed=4)

    removed = first[4]
    fewer = build_sciq.select_subset([c for c in candidates if c is not removed], 10, seed=3)
    assert [c for c in first if c is not removed] == fewer[:9]


# --- rationale ----------------------------------------------------------------------------------

def test_build_rationale_is_one_sentence_from_the_evidence_and_seeded():
    evidence = "The fusion of a sperm and an egg is a process called fertilization."
    first = build_sciq.build_rationale(evidence, "fertilization", random.Random(1))
    assert first == build_sciq.build_rationale(evidence, "fertilization", random.Random(1))
    assert first.endswith(".")
    assert "sperm and an egg" in first
    assert first != evidence


def test_build_rationale_varies_its_wording():
    evidence = "The nephron is the functional unit of the kidney."
    rationales = {build_sciq.build_rationale(evidence, "kidneys", random.Random(s))
                  for s in range(200)}
    assert len(rationales) >= 5

    facts = [(f"The {name} is the main organ of the {system} system.", name)
             for name, system in [("heart", "circulatory"), ("lung", "respiratory"),
                                  ("stomach", "digestive"), ("brain", "nervous"),
                                  ("kidney", "excretory"), ("skin", "integumentary")] * 20]
    built = [build_sciq.build_rationale(e, a, random.Random(i)) for i, (e, a) in enumerate(facts)]
    # Remove the evidence itself; what is left is the frame wording around it.
    frame_words = [r.replace(e.rstrip("."), "").replace(e[0].lower() + e[1:-1], "")
                   for r, (e, _) in zip(built, facts)]
    _, frame_share = build_sciq.rationale_phrase_share(frame_words, n=3)
    assert frame_share < 0.35


def test_build_rationale_cuts_long_evidence_to_the_answer_clause():
    evidence = ("Plants need many things to grow well in a garden over a long season of the year; "
                "chlorophyll absorbs the light that drives photosynthesis in the leaves of plants "
                "and gives them their green colour every spring")
    rationale = build_sciq.build_rationale(evidence, "chlorophyll", random.Random(0))
    assert "garden" not in rationale
    assert "chlorophyll absorbs the light" in rationale.lower()


def test_build_rationale_never_exceeds_the_word_limit():
    evidence = ("When the warm moist air near the surface of the ocean rises quickly into the cooler "
                "upper atmosphere over many days in the late summer season the water vapour "
                "condenses into towering clouds that release heat and feed a hurricane")
    for seed in range(40):
        rationale = build_sciq.build_rationale(evidence, "a hurricane", random.Random(seed))
        assert len(rationale.split()) <= build_sciq.RATIONALE_MAX_WORDS
        assert "hurricane" in rationale


def test_build_rationale_keeps_proper_noun_capitals():
    evidence = "Mendel studied inheritance in pea plants."
    for seed in range(50):
        rationale = build_sciq.build_rationale(evidence, "pea plants", random.Random(seed))
        assert "mendel" not in rationale


# --- heuristic labels ---------------------------------------------------------------------------

@pytest.mark.parametrize("question, level", [
    ("What is the name of the magnetic material found in lava?", Bloom.REMEMBER),
    ("Why do leaves change colour in autumn?", Bloom.UNDERSTAND),
    ("What is the main function of the kidney?", Bloom.UNDERSTAND),
    ("How do mitosis and meiosis differ from each other?", Bloom.ANALYZE),
    ("Calculate the speed of a car that travels 100 m in 20 s.", Bloom.APPLY),
    ("How far does a car travel in 3 hours at 50 km/h?", Bloom.APPLY),
    ("What do you call a close relationship between two species that benefits both?",
     Bloom.REMEMBER),
    ("What factor largely determines the distinguishing features of terrestrial biomes?",
     Bloom.REMEMBER),
])
def test_heuristic_bloom_follows_question_patterns(question, level):
    assert build_sciq.heuristic_bloom(question) == level


def test_heuristic_bloom_calls_a_copied_sentence_recall():
    question = "Because of the wave character of matter, orbits give way to a cloud of what?"
    evidence = "Because of the wave character of matter, orbits give way to a cloud of probability."
    assert build_sciq.heuristic_bloom(question) == Bloom.UNDERSTAND
    assert build_sciq.heuristic_bloom(question, evidence) == Bloom.REMEMBER


def test_distractor_closeness_ignores_shared_words():
    assert build_sciq.distractor_closeness("anaerobic", "aerobic") >= build_sciq.CLOSE_DISTRACTOR_SCORE
    assert build_sciq.distractor_closeness("valence electrons", "force electrons") < 60
    assert build_sciq.distractor_closeness("cell", "cell wall") > 0


def test_heuristic_difficulty_easy_for_copied_wording_hard_for_paraphrase():
    copied = build_sciq.EvidenceMatch("Alkenes with the same atoms but different shapes are "
                                      "called isomers.", 0, 10, "exact", 100.0)
    assert build_sciq.heuristic_difficulty(
        "Alkenes with the same atoms but different shapes are called what?", "isomers",
        ["alcohols", "monomers", "polymers"], copied, Bloom.REMEMBER) == Difficulty.EASY
    paraphrase = build_sciq.EvidenceMatch("Two major categories of mutations are germline "
                                          "mutations and somatic mutations.", 0, 10, "fuzzy", 85.0)
    assert build_sciq.heuristic_difficulty(
        "How do inherited changes differ from changes in body cells?", "germline and somatic",
        ["german and somatic", "plastic and somatic", "homologous and somatic"], paraphrase,
        Bloom.ANALYZE) == Difficulty.HARD


# --- LLM labelling ------------------------------------------------------------------------------

def test_llm_labeler_sends_schema_and_resumes_from_cache(tmp_path):
    cache_path = tmp_path / "labels.jsonl"
    candidate = candidate_for(MAGNETITE)
    client = FakeClient()
    outcome = build_sciq.LLMLabeler(client, build_sciq.LabelCache(cache_path)).label(candidate)
    assert (outcome.bloom, outcome.difficulty, outcome.cached) == (
        Bloom.UNDERSTAND, Difficulty.MEDIUM, False)
    request = client.requests[0]
    assert request["schema"] == build_sciq.LABEL_SCHEMA
    assert request["temperature"] == build_sciq.LABEL_TEMPERATURE
    assert request["messages"][0]["content"] == build_sciq.LABEL_SYSTEM_PROMPT
    assert "magnetite" in request["messages"][1]["content"]

    resumed_client = FakeClient()
    resumed = build_sciq.LLMLabeler(resumed_client, build_sciq.LabelCache(cache_path))
    again = resumed.label(candidate)
    assert again.cached and again.bloom == Bloom.UNDERSTAND
    assert resumed_client.requests == []


def test_llm_labeler_does_not_cache_failures(tmp_path):
    cache_path = tmp_path / "labels.jsonl"
    candidate = candidate_for(MAGNETITE)
    bad = build_sciq.LLMLabeler(FakeClient('{"bloom": "memorize"}'),
                                build_sciq.LabelCache(cache_path)).label(candidate)
    assert bad.error.startswith("bad_reply")
    down = build_sciq.LLMLabeler(FakeClient(fail=True),
                                 build_sciq.LabelCache(cache_path)).label(candidate)
    assert down.error.startswith("llm_error")
    assert not cache_path.exists()


def test_label_cache_skips_a_line_cut_by_a_killed_run(tmp_path):
    cache_path = tmp_path / "labels.jsonl"
    cache_path.write_text('{"key": "k1", "bloom": "apply", "difficulty": "hard"}\n{"key": "k2", "bl',
                          encoding="utf-8")
    cache = build_sciq.LabelCache(cache_path)
    assert len(cache) == 1 and cache.get("k1")["bloom"] == "apply"


def test_label_cache_key_depends_on_model_and_content():
    candidate = candidate_for(MAGNETITE)
    key = build_sciq.LabelCache.key(candidate, "gemma3:4b")
    assert key == build_sciq.LabelCache.key(candidate, "gemma3:4b")
    assert key != build_sciq.LabelCache.key(candidate, "other-model")
    assert key != build_sciq.LabelCache.key(candidate_for(FERTILIZATION), "gemma3:4b")


# --- records and end to end ---------------------------------------------------------------------

def test_to_records_matches_the_source_item_format():
    candidate = candidate_for(MAGNETITE, index=7)
    candidate.passage_id = "sciq-train-7"
    item = build_sciq.to_item(candidate, Bloom.REMEMBER, Difficulty.EASY, seed=0)
    [record] = build_sciq.to_records([(candidate, item)])
    assert set(record) == {"source", "passage_id", "lang", "title", "heading", "passage", "items",
                           "license"}
    assert record["source"] == "sciq" and record["lang"] == "en"
    assert record["passage_id"] == "sciq-train-7"
    assert record["license"] == "CC BY-NC 3.0"
    assert record["title"] is None and record["heading"] is None
    [stored] = record["items"]
    parsed = GeneratedMCQ.model_validate(stored)
    assert parsed.evidence in record["passage"]
    assert parsed.distractors == ["meteorite", "hemoglobin", "magnemite"]
    assert list(stored) == ["bloom", "difficulty", "evidence", "stem", "correct_answer",
                            "distractors", "rationale"]


def test_cohen_kappa():
    assert build_sciq.cohen_kappa(["a", "b", "a", "b"], ["a", "b", "a", "b"]) == pytest.approx(1.0)
    assert build_sciq.cohen_kappa(["a", "a", "b", "b"], ["a", "b", "a", "b"]) == pytest.approx(0.0)
    assert build_sciq.cohen_kappa(["a", "a"], ["a", "a"]) is None
    assert build_sciq.cohen_kappa([], []) is None


def write_parquet(path, rows):
    pq.write_table(pa.Table.from_pylist(rows), path)


def test_main_heuristic_build_from_local_parquet(tmp_path):
    parquet = tmp_path / "train.parquet"
    write_parquet(parquet, [MAGNETITE, FERTILIZATION,
                            sciq_row("Q?", "x", ["a", "b", "c"], "")])
    out, stats_path = tmp_path / "sciq.jsonl", tmp_path / "stats.json"
    assert build_sciq.main(["--label", "heuristic", "--parquet", str(parquet), "--out", str(out),
                            "--stats", str(stats_path)]) == 0
    records = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [r["passage_id"] for r in records] == ["sciq-train-0", "sciq-train-1"]
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    assert stats["rows"] == 3 and stats["kept_items"] == 2
    assert stats["skipped"] == {"empty_support": 1}
    assert "llm" not in stats


def test_main_llm_limit_reports_agreement(tmp_path, monkeypatch):
    parquet = tmp_path / "train.parquet"
    write_parquet(parquet, [MAGNETITE, FERTILIZATION])
    client = FakeClient('{"bloom": "remember", "difficulty": "easy"}')
    monkeypatch.setattr(build_sciq, "make_client", lambda *args, **kwargs: client)
    out, stats_path = tmp_path / "llm.jsonl", tmp_path / "stats.json"
    assert build_sciq.main(["--label", "llm", "--limit", "1", "--parquet", str(parquet),
                            "--out", str(out), "--stats", str(stats_path),
                            "--cache", str(tmp_path / "cache.jsonl")]) == 0
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    assert stats["kept_items"] == 1 and len(client.requests) == 1
    assert stats["llm"]["calls"] == 1
    assert stats["llm"]["agreement_with_heuristic"]["bloom"] in (0.0, 1.0)
    assert stats["bloom"] == {"remember": 1}

    assert build_sciq.main(["--label", "llm", "--limit", "1", "--parquet", str(parquet),
                            "--out", str(out), "--stats", str(stats_path),
                            "--cache", str(tmp_path / "cache.jsonl")]) == 0
    rerun = json.loads(stats_path.read_text(encoding="utf-8"))["llm"]
    assert len(client.requests) == 1
    assert (rerun["calls"], rerun["cache_hits"]) == (0, 1)
    assert rerun["cached_items_seconds_per_item_when_labelled"] == pytest.approx(0.5)
    assert rerun["projected_minutes_for_max_items"] == pytest.approx(0.5 * 3000 / 60, abs=0.1)
