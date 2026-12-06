"""
Tests for training/build_sft.py: decontamination, dedupe, item checks, packing, split by passage,
row format and the readiness verdict. No network, no GPU, no tokenizer download.

    uv run pytest training/tests/test_build_sft.py -q -p no:cacheprovider
"""

import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

import pytest

from qgen.prompts import FIELD_ORDER, PROMPT_VERSION, SHORT_SYSTEM_PROMPT
from qgen.schema import GeneratedMCQ, GeneratedSet

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("build_sft", ROOT / "training" / "build_sft.py")
build_sft = importlib.util.module_from_spec(_spec)
sys.modules["build_sft"] = build_sft
_spec.loader.exec_module(build_sft)

TEST_LESSON_EN = (
    "# Volcano\n\n"
    "A volcano is a rupture in the crust of a planetary body that lets hot lava escape.\n"
    "Volcanic ash clouds can travel thousands of kilometres and ground aircraft for days."
)
TEST_LESSON_TH = "# ภูเขาไฟ\n\nภูเขาไฟคือรอยแยกบนเปลือกโลกที่ทำให้หินหนืดร้อนพุ่งออกมาสู่ผิวโลกได้"


def item(stem="What does the passage describe?", key="a river delta", bloom="remember",
         difficulty="easy", evidence="Rivers carry sand to the sea."):
    return {
        "bloom": bloom, "difficulty": difficulty, "evidence": evidence, "stem": stem,
        "correct_answer": key, "distractors": ["a glacier", "a desert", "a forest"],
        "rationale": "The passage says so.",
    }


def record(passage_id, passage, items, *, source="sciq", lang="en", title=None, document_id=None,
           heading=None):
    data = {"source": source, "passage_id": passage_id, "lang": lang, "title": title,
            "heading": heading, "passage": passage, "items": items, "license": "test"}
    if document_id:
        data["document_id"] = document_id
    return data


@pytest.fixture
def test_dir(tmp_path):
    lessons = tmp_path / "test"
    lessons.mkdir()
    for lesson_id, lang, title, text in (("en-volcano", "en", "Volcano", TEST_LESSON_EN),
                                          ("th-volcano", "th", "ภูเขาไฟ", TEST_LESSON_TH)):
        (lessons / f"{lesson_id}.json").write_text(json.dumps(
            {"id": lesson_id, "lang": lang, "title": title, "text": text}, ensure_ascii=False),
            encoding="utf-8")
    return lessons


@pytest.fixture
def passage_dir(tmp_path):
    passages = tmp_path / "passages"
    passages.mkdir()
    (passages / "EXCLUSION_LIST.tsv").write_text(
        "lang\ttitle\tkind\ttest_id\nen\tVolcanoes\ttest-redirect\ten-volcano\n", encoding="utf-8")
    for passage_id, lang, title, counterpart in (("th-1", "th", "แม่น้ำ", "River"),
                                                 ("en-2", "en", "River", None)):
        (passages / f"{passage_id}.json").write_text(json.dumps(
            {"id": passage_id, "lang": lang, "title": title, "counterpart": counterpart,
             "text": "x"}, ensure_ascii=False), encoding="utf-8")
    cache = passages / "_cache"
    cache.mkdir()
    (cache / "listings-en.json").write_text("{}", encoding="utf-8")
    return passages


def write_items(directory, name, records):
    directory.mkdir(exist_ok=True)
    (directory / name).write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")


def source_records(tmp_path, records):
    write_items(tmp_path / "items", "src.jsonl", records)
    stats = build_sft.BuildStats()
    return build_sft.read_records(tmp_path / "items", stats), stats


# --- decontamination ---------------------------------------------------------------------------


def test_decontamination_drops_by_title_hash_and_ngram_and_keeps_clean_records(
        tmp_path, test_dir, passage_dir):
    test = build_sft.load_test_set(test_dir, passage_dir / "EXCLUSION_LIST.tsv")
    records, stats = source_records(tmp_path, [
        record("r-title", "Rivers carry sand to the sea.", [item()], title="volcano"),
        record("r-redirect", "Rivers carry sand to the sea.", [item()], title="Volcanoes"),
        record("r-hash", "Intro line.\nVolcanic ash clouds can travel thousands of kilometres "
               "and ground aircraft for days.", [item()]),
        record("r-ngram", "Rivers carry sand. A volcano is a rupture in the crust of a "
               "planetary body, they say.", [item()]),
        record("r-item-ngram", "Rivers carry sand to the sea.", [item(
            stem="Which body lets hot lava escape through a rupture in the crust of a planetary "
                 "body?")]),
        record("r-thai", "แม่น้ำพาตะกอนทรายไปสู่ทะเลและทำให้เกิดดินดอนสามเหลี่ยมปากแม่น้ำ",
               [item(evidence="แม่น้ำพาตะกอนทรายไปสู่ทะเล")], lang="th"),
        record("r-clean", "Rivers carry sand to the sea and build deltas.", [item()]),
    ])
    clean = build_sft.decontaminate(records, test, stats)

    assert [r.passage_id for r in clean] == ["r-thai", "r-clean"]
    assert dict(stats.decontaminated["sciq"]) == {"title": 2, "hash": 1, "ngram": 2}
    assert stats.shared_ngram_examples and stats.shared_ngram_examples[0]["shared"] >= 1


def test_thai_overlap_uses_character_shingles(tmp_path, test_dir, passage_dir):
    test = build_sft.load_test_set(test_dir, passage_dir / "EXCLUSION_LIST.tsv")
    copied = "บทนำ " + TEST_LESSON_TH.split("\n\n")[1][:-6]  # a 61-character test sentence, cut short
    records, stats = source_records(tmp_path, [
        record("th-copy", copied, [item(evidence="ภูเขาไฟคือรอยแยก")], lang="th")])
    rule, shared = build_sft.contamination(records[0], test)
    assert rule == "ngram" and all(len(gram) == build_sft.THAI_SHINGLE_CHARS for gram in shared)


def test_a_shared_thai_name_alone_is_not_contamination(tmp_path):
    name = "พระบาทสมเด็จพระมงกุฎเกล้าเจ้าอยู่หัว"
    test = build_sft.TestSet(set(), set(), {"th": build_sft.ngrams(f"ในรัชสมัย {name} มีการปฏิรูป", "th")})
    records, _ = source_records(tmp_path, [
        record("th-name", f"{name} ทรงก่อตั้งโรงเรียนแห่งใหม่", [item(evidence="ทรงก่อตั้ง")], lang="th")])
    assert build_sft.contamination(records[0], test) == (None, [])


def test_invalid_items_are_counted_and_dropped(tmp_path):
    bad = item()
    bad["distractors"] = ["a river delta", "a desert", "a forest"]  # repeats the key
    records, stats = source_records(tmp_path, [
        record("p1", "Rivers carry sand.", [bad, item(stem="Another question?")]),
        record("p2", "Only a bad item here.", [bad]),
    ])
    assert [r.passage_id for r in records] == ["p1"] and len(records[0].items) == 1
    assert stats.invalid_items["sciq"] == 2 and stats.read["sciq/en"]["items"] == 3


def test_a_torn_line_is_counted_and_skipped(tmp_path):
    good = json.dumps(record("p1", "Rivers carry sand to the sea.", [item()]))
    items_dir = tmp_path / "items"
    items_dir.mkdir()
    (items_dir / "selfgen-en.jsonl").write_text(good + "\n" + '{"passage_id": "p2", "ite' + "\n",
                                                 encoding="utf-8")
    stats = build_sft.BuildStats()
    records = build_sft.read_records(items_dir, stats)
    assert [r.passage_id for r in records] == ["p1"] and stats.bad_lines == {"selfgen-en.jsonl": 1}


def test_read_counts_are_per_source_and_language(tmp_path):
    _, stats = source_records(tmp_path, [
        record("e1", "Rivers carry sand.", [item(), item(stem="Two?")], source="selfgen"),
        record("t1", "แม่น้ำพาตะกอน", [item(stem="สาม?")], source="selfgen", lang="th"),
    ])
    assert stats.read["selfgen/en"] == {"records": 1, "items": 2}
    assert stats.read["selfgen/th"] == {"records": 1, "items": 1}


# --- dedupe ----------------------------------------------------------------------------------


def test_dedupe_drops_repeated_items_and_merges_repeated_passages(tmp_path):
    records, stats = source_records(tmp_path, [
        record("p1", "Rivers carry sand to the sea.", [item(stem="Q one?")]),
        record("p2", "rivers  carry sand to the SEA", [item(stem="Q two?")]),
        record("p3", "A different passage.", [item(stem="q ONE"), item(stem="Q three?")]),
    ])
    kept = build_sft.dedupe(records, stats)
    assert [r.passage_id for r in kept] == ["p1", "p3"]
    assert [i.stem for i in kept[0].items] == ["Q one?", "Q two?"]
    assert [i.stem for i in kept[1].items] == ["Q three?"]
    assert stats.duplicate_passages["sciq"] == 1 and stats.duplicate_items["sciq"] == 1


# --- item checks, packing, cap and readiness -------------------------------------------------


THAI_PASSAGE = "แม่น้ำพาตะกอนทรายไปสู่ทะเลและทำให้เกิดดินดอนสามเหลี่ยมปากแม่น้ำ"


def thai_item(evidence=THAI_PASSAGE, stem="แม่น้ำพาอะไรไปสู่ทะเล?", key="ตะกอนทราย"):
    return {"bloom": "remember", "difficulty": "easy", "evidence": evidence, "stem": stem,
            "correct_answer": key, "distractors": ["ก้อนหินใหญ่", "น้ำแข็ง", "ไม้ลอยน้ำ"],
            "rationale": "บทเรียนบอกว่าแม่น้ำพาตะกอนทรายไปสู่ทะเล"}


def test_check_items_copies_evidence_exactly_and_drops_items_the_app_would_reject(tmp_path):
    torn = THAI_PASSAGE.replace("ทะเล", "ทะ-เล")       # the generator's stray hyphen
    echo = thai_item(stem="ตะกอนทรายไปที่ใด?", key="ตะกอนทราย")  # only the key repeats the stem
    records, stats = source_records(tmp_path, [
        record("th-1#0", THAI_PASSAGE, [thai_item(evidence=torn), echo], source="selfgen", lang="th"),
        record("en-1#0", "Rivers carry sand to the sea.", [item(evidence="Invented text, not there.")],
               source="selfgen"),
    ])
    kept = build_sft.check_items(records, stats)
    assert [r.passage_id for r in kept] == ["th-1#0"] and len(kept[0].items) == 1
    assert kept[0].items[0].evidence in THAI_PASSAGE
    assert stats.evidence_copied["selfgen"] == 1
    assert stats.failed_checks["selfgen"]["stem_echo"] == 1
    assert stats.failed_checks["selfgen"]["evidence"] == 1
    assert stats.failed_checks["selfgen"]["items_dropped"] == 2


def test_pack_records_builds_rows_of_one_to_four_items_in_bloom_order(tmp_path):
    levels = ["apply", "remember", "analyze", "understand"]
    sciq = [record(f"sciq-train-{i}", f"Passage {i}: rivers carry sand to the sea.",
                   [item(stem=f"Q{i}?", bloom=levels[i % 4], evidence=f"Passage {i}: rivers")])
            for i in range(40)]
    selfgen = [record("th-1#0", THAI_PASSAGE, [thai_item()], source="selfgen", lang="th")]
    records, stats = source_records(tmp_path, sciq + selfgen)
    packed = build_sft.pack_records(records, seed=0, stats=stats)

    rows = [r for r in packed if r.source == "sciq"]
    assert [r.passage_id for r in packed if r.source == "selfgen"] == ["th-1#0"]
    assert sum(len(r.items) for r in rows) == 40 and stats.packed["sciq"]["records_in"] == 40
    assert {len(r.items) for r in rows} <= {1, 2, 3, 4} and max(len(r.items) for r in rows) > 1
    order = [b.value for b in build_sft.Bloom]
    for row in rows:
        ranks = [order.index(i.bloom.value) for i in row.items]
        assert ranks == sorted(ranks)
        assert all(i.evidence in row.passage for i in row.items)
        assert row.group_key == row.passage_id


def test_cap_records_keeps_a_seeded_sample_per_source(tmp_path, monkeypatch):
    monkeypatch.setattr(build_sft, "SOURCE_MAX_ROWS", {"sciq": 5})
    records, stats = source_records(tmp_path, [
        record(f"s{i}", f"Passage {i}.", [item(stem=f"Q{i}?")]) for i in range(12)])
    kept = build_sft.cap_records(records, seed=1, stats=stats)
    assert len(kept) == 5 and stats.capped["sciq"] == 7
    assert [r.passage_id for r in kept] == [r.passage_id for r in build_sft.cap_records(
        records, seed=1, stats=build_sft.BuildStats())]


def test_readiness_needs_enough_thai_rows_a_thai_val_and_a_thai_share():
    ready = build_sft.readiness_problems(
        Counter({("selfgen", "th"): 400, ("sciq", "en"): 1000}), Counter({("selfgen", "th"): 20}))
    assert ready == []
    problems = build_sft.readiness_problems(
        Counter({("selfgen", "th"): 4, ("sciq", "en"): 2845}), Counter({("sciq", "en"): 150}))
    assert len(problems) == 3 and "4 Thai train rows" in problems[0] and "0 Thai val" in problems[1]


# --- split -----------------------------------------------------------------------------------


def test_split_keeps_documents_and_counterparts_together(tmp_path, passage_dir):
    many = [record(f"sciq-{i}", f"Passage number {i}.", [item(stem=f"Q{i}?")]) for i in range(60)]
    selfgen = [
        record(f"th-1#{i}", f"ข้อความตอนที่ {i}", [item(stem=f"T{i}?")], source="selfgen",
               lang="th", document_id="th-1") for i in range(3)
    ] + [record("en-2#0", "River text.", [item(stem="E0?")], source="selfgen",
                document_id="en-2")]
    records, _ = source_records(tmp_path, many + selfgen)
    links = build_sft.counterpart_links(passage_dir)
    assert ("th-1", "en-2") in links

    for seed in range(5):
        train, val = build_sft.split_records(records, links, val_share=0.05, seed=seed)
        assert len(train) + len(val) == len(records)
        assert sum(r.source == "sciq" for r in val) == 3            # round(0.05 * 60)
        assert not any(r.source == "selfgen" for r in val)           # stratum under the minimum
        assert not {r.passage_id for r in train} & {r.passage_id for r in val}


def test_split_puts_linked_groups_in_the_same_split():
    rec = lambda pid, doc, lang: build_sft.SourceRecord(  # noqa: E731
        "selfgen", pid, doc, lang, None, None, "text", [GeneratedMCQ.model_validate(item())],
        "x", "f")
    records = ([rec(f"th-{i}#0", f"th-{i}", "th") for i in range(30)]
               + [rec(f"en-{i}#0", f"en-{i}", "en") for i in range(30)])
    links = [(f"th-{i}", f"en-{i}") for i in range(30)]
    train, val = build_sft.split_records(records, links, val_share=0.1, seed=1)
    val_ids = {r.group_key.split("-")[1] for r in val}
    assert val and all({r.lang for r in val if r.group_key.split("-")[1] == n} == {"th", "en"}
                       for n in val_ids)


# --- row format ------------------------------------------------------------------------------


def test_training_row_has_short_prompt_matching_slots_and_ordered_completion(tmp_path):
    thai_items = [item(stem="คำถามหนึ่ง?", key="คำตอบ", bloom="apply", difficulty="hard",
                       evidence="ข้อความ"),
                  item(stem="คำถามสอง?", key="อีกคำตอบ", bloom="remember", difficulty="medium",
                       evidence="ข้อความ")]
    records, _ = source_records(tmp_path, [
        record("th-9#2", "ข้อความในบทเรียน", thai_items, source="selfgen", lang="th",
               title="บทเรียน", heading="หัวข้อ")])
    row = build_sft.training_row(records[0])

    assert [m["role"] for m in row["prompt"]] == ["system", "user"]
    assert row["prompt"][0]["content"] == SHORT_SYSTEM_PROMPT
    user = row["prompt"][1]["content"]
    assert "Lesson: บทเรียน" in user and "Section: หัวข้อ" in user
    assert user.endswith("Write 2 questions in Thai:\n1. apply, hard\n2. remember, medium")
    assert row["source"] == "selfgen" and row["passage_id"] == "th-9#2" and row["lang"] == "th"
    assert row["document_id"] == "th-9" and row["split_group"] == "th-9"
    assert row["prompt_version"] == PROMPT_VERSION

    assert len(row["completion"]) == 1 and row["completion"][0]["role"] == "assistant"
    content = row["completion"][0]["content"]
    assert "คำถามหนึ่ง" in content                              # ensure_ascii=False
    parsed = json.loads(content)
    assert [list(i) for i in parsed["items"]] == [list(FIELD_ORDER)] * 2
    assert GeneratedSet.model_validate(parsed).items[0].bloom.value == "apply"


def test_chatml_and_estimated_token_lengths():
    row = {"prompt": [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}],
           "completion": [{"role": "assistant", "content": "a" * 435}], "lang": "en"}
    assert build_sft.chatml(row["prompt"], generation_prompt=True).endswith(
        "<|im_start|>user\nu<|im_end|>\n<|im_start|>assistant\n")
    lengths = build_sft.token_lengths(row, None)
    assert lengths["total"] == lengths["prompt"] + lengths["completion"]
    assert lengths["completion"] >= 100


# --- whole script ----------------------------------------------------------------------------


def test_main_writes_marked_files_and_refuses_a_set_without_enough_thai(tmp_path, test_dir,
                                                                         passage_dir):
    items_dir = tmp_path / "items"
    write_items(items_dir, "sciq.jsonl",
                [record(f"sciq-{i}", f"Passage {i} about rivers and sand.",
                        [item(stem=f"Q{i}?", evidence=f"Passage {i} about rivers and sand.")])
                 for i in range(40)]
                + [record("sciq-bad", "Text.", [item()], title="Volcano")])
    write_items(items_dir, "selfgen-th.jsonl", [
        record("th-1#0", THAI_PASSAGE, [thai_item()], source="selfgen", lang="th", title="แม่น้ำ",
               document_id="th-1")])
    (items_dir / "sciq.stats.json").write_text(json.dumps({"skipped": {"openstax_like": 7}}),
                                               encoding="utf-8")
    out_dir, card = tmp_path / "out", tmp_path / "card.md"
    argv = ["--items-dir", str(items_dir), "--test-dir", str(test_dir), "--passage-dir",
            str(passage_dir), "--out-dir", str(out_dir), "--data-card", str(card), "--no-tokenizer"]

    assert build_sft.main(argv) == 2
    train = [json.loads(l) for l in (out_dir / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    val = [json.loads(l) for l in (out_dir / "val.jsonl").read_text(encoding="utf-8").splitlines()]
    items = [i for row in train + val for i in json.loads(row["completion"][0]["content"])["items"]]
    assert len(items) == 41 and len(train) + len(val) < 41          # SciQ packed into rows
    assert all({"document_id", "split_group"} <= set(row) for row in train + val)
    stats = json.loads((out_dir / "build_stats.json").read_text(encoding="utf-8"))
    reasons = stats["not_ready_reasons"]
    assert stats["ready_to_train"] is False and "Thai train rows" in reasons[0]
    assert "Thai val rows" in reasons[1] and "MIN_THAI_ROW_SHARE" in reasons[2]
    # The set has single-answer rows only: the type rules ask for multi and true/false too.
    assert any("0 multi train rows" in r for r in reasons[3:])
    assert any("0 true_false train rows" in r for r in reasons[3:])
    assert any("single-2 (0)" in r and "multi-6 (0)" in r for r in reasons[3:])
    assert stats["decontaminated"] == {"sciq": {"title": 1}}
    assert stats["train"]["selfgen/th"] == {"records": 1, "items": 1}
    assert stats["read"]["sciq/en"] == {"records": 41, "items": 41}
    text = card.read_text(encoding="utf-8")
    for needle in ("Ready to train: NO", "CC BY-NC 3.0", "CC BY-SA 4.0", "| sciq/en |",
                   "| selfgen/th | 1 | 1 |", "7 SciQ rows were dropped for OpenStax",
                   "Token lengths", "qgen.text.estimate_tokens"):
        assert needle in text

    assert build_sft.main(argv + ["--allow-not-ready"]) == 0
