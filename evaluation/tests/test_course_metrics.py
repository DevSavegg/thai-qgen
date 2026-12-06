"""
Tests for evaluation/course_metrics.py on small hand-computed fixtures. No stored run, model or
network is needed.
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("course_metrics",
                                               ROOT / "evaluation" / "course_metrics.py")
cm = importlib.util.module_from_spec(_spec)
sys.modules["course_metrics"] = cm
_spec.loader.exec_module(cm)

QWEN3_4B = {"hidden_size": 2560, "intermediate_size": 9728, "num_attention_heads": 32,
            "num_key_value_heads": 8, "head_dim": 128, "num_hidden_layers": 36,
            "vocab_size": 151936, "tie_word_embeddings": True}
"""The Qwen3-4B config.json values the count depends on."""


# ---------------------------------------------------------------------------------------------
# Ranking


def test_rank_metrics_hand_example():
    m = cm.rank_metrics([1, None, 5])
    assert m["mrr@10"] == pytest.approx((1 + 0 + 0.2) / 3)
    assert m["mrr@10"] == pytest.approx(0.4)
    assert m["ndcg@10"] == pytest.approx((1 + 0 + 1 / math.log2(6)) / 3)
    # 1 / log2(6) = 0.3869, so (1 + 0 + 0.3869) / 3 = 0.4623
    assert round(m["ndcg@10"], 4) == 0.4623
    assert m["recall@1"] == pytest.approx(1 / 3)
    assert m["recall@5"] == pytest.approx(2 / 3)
    assert m["recall@10"] == pytest.approx(2 / 3)
    assert m["p@5"] == pytest.approx((0.2 + 0 + 0.2) / 3)


def test_map_equals_mrr_with_one_relevant_passage():
    ranks = [1, 2, 3, None, 7, 10, 11, 4]
    m = cm.rank_metrics(ranks)
    assert m["map@10"] == pytest.approx(m["mrr@10"])
    assert m["mrr@10"] == pytest.approx((1 + 1 / 2 + 1 / 3 + 1 / 7 + 1 / 10 + 1 / 4) / 8)


def test_precision_never_passes_one_over_k_with_one_relevant():
    m = cm.rank_metrics([1, 1, 1])
    assert m["p@5"] == pytest.approx(0.2) == m["p@5_ceiling"]
    assert m["recall@5"] == 1.0


def test_rank_beyond_cutoff_scores_zero():
    m = cm.rank_metrics([11, 50])
    assert m["mrr@10"] == m["ndcg@10"] == m["map@10"] == m["recall@10"] == 0.0


def test_empty_ranks_give_zero():
    assert cm.rank_metrics([])["mrr@10"] == 0.0


def test_average_precision_with_two_relevant():
    # relevant at ranks 1 and 3: (1/1 + 2/3) / 2
    assert cm.average_precision_at_k([1, 3], 2, 10) == pytest.approx((1 + 2 / 3) / 2)
    # only one of two found in the top 10
    assert cm.average_precision_at_k([2, 12], 2, 10) == pytest.approx(0.5 / 2)


def test_ndcg_with_two_relevant():
    dcg = 1 / math.log2(2) + 1 / math.log2(4)
    ideal = 1 / math.log2(2) + 1 / math.log2(3)
    assert cm.ndcg_at_k([1, 3], 2, 10) == pytest.approx(dcg / ideal)
    assert cm.ndcg_at_k([1, 2], 2, 10) == pytest.approx(1.0)
    assert cm.ndcg_at_k([], 0, 10) == 0.0


def test_precision_at_k_rejects_zero():
    with pytest.raises(ValueError):
        cm.precision_at_k([1], 0)


def test_gain_per_candidate():
    gains = cm.gain_per_candidate([(20, 0.87), (10, 0.86), (50, 0.873)])
    assert [(g["from"], g["to"]) for g in gains] == [(10, 20), (20, 50)]
    assert gains[0]["delta"] == pytest.approx(0.01)
    assert gains[0]["per_candidate"] == pytest.approx(0.001)
    assert gains[1]["per_candidate"] == pytest.approx(0.003 / 30)


def test_gain_per_candidate_rejects_repeated_depth():
    with pytest.raises(ValueError):
        cm.gain_per_candidate([(10, 0.1), (10, 0.2)])


# ---------------------------------------------------------------------------------------------
# Classification


def test_confusion_hand_example():
    # (checker pass, judge pass, weight); fail is positive
    t = cm.confusion([(False, False, 1.0)] * 6 + [(False, True, 1.0)] * 2
                     + [(True, False, 1.0)] * 3 + [(True, True, 1.0)] * 9)
    assert (t.tp, t.fp, t.fn, t.tn, t.n) == (6, 2, 3, 9, 20)
    assert t.precision == pytest.approx(0.75)
    assert t.recall == pytest.approx(6 / 9)
    assert t.f1 == pytest.approx(2 * 0.75 * (6 / 9) / (0.75 + 6 / 9))
    assert t.false_reject == pytest.approx(0.25)
    assert t.false_accept == pytest.approx(3 / 12)
    # po = 15/20, checker fails 8/20, judge fails 9/20, pe = .4*.45 + .6*.55 = .51
    assert t.kappa == pytest.approx((0.75 - 0.51) / (1 - 0.51))


def test_confusion_weights_count():
    t = cm.confusion([(False, False, 3.0), (False, True, 1.0), (True, True, 2.0)])
    assert t.n == 3
    assert t.total == pytest.approx(6.0)
    assert t.precision == pytest.approx(0.75)
    assert t.recall == pytest.approx(1.0)


def test_confusion_undefined_rates():
    t = cm.confusion([(True, True, 1.0), (True, True, 1.0)])
    assert t.precision is None and t.recall is None and t.f1 is None
    assert t.kappa is None
    assert t.false_accept == 0.0


def test_kappa_matches_calibration_formula():
    # the same table through calibrate_checker.cohen_kappa's definition, keyed (gemma, judge)
    table = {(True, True): 9.0, (True, False): 3.0, (False, True): 2.0, (False, False): 6.0}
    total = sum(table.values())
    po = (table[(True, True)] + table[(False, False)]) / total
    g = (table[(True, True)] + table[(True, False)]) / total
    j = (table[(True, True)] + table[(False, True)]) / total
    pe = g * j + (1 - g) * (1 - j)
    t = cm.confusion([(c, jd, w) for (c, jd), w in table.items()])
    assert t.kappa == pytest.approx((po - pe) / (1 - pe))


# ---------------------------------------------------------------------------------------------
# Parameters and perplexity


def test_lora_parameters_qwen3_4b():
    lora = cm.lora_parameters(QWEN3_4B, 32, cm.ALL_LINEAR)
    assert lora["per_module"]["q_proj"] == 32 * (2560 + 4096)
    assert lora["per_module"]["k_proj"] == 32 * (2560 + 1024)
    assert lora["per_module"]["down_proj"] == 32 * (9728 + 2560)
    assert lora["per_layer"] == 1_835_008
    assert lora["total"] == 66_060_288


def test_lora_parameters_subset_and_unknown_target():
    assert cm.lora_parameters(QWEN3_4B, 8, ["q_proj", "v_proj"])["per_layer"] == \
        8 * (2560 + 4096) + 8 * (2560 + 1024)
    with pytest.raises(ValueError):
        cm.lora_parameters(QWEN3_4B, 8, ["lm_head"])


def test_base_parameters_qwen3_4b():
    base = cm.base_parameters(QWEN3_4B)
    assert base == 4_022_468_096
    assert round((base + 66_060_288) / 1e9, 2) == 4.09


def test_base_parameters_untied_embeddings_double():
    tied = cm.base_parameters(QWEN3_4B)
    untied = cm.base_parameters({**QWEN3_4B, "tie_word_embeddings": False})
    assert untied - tied == 151936 * 2560


def test_perplexity():
    assert cm.perplexity(0.0) == 1.0
    assert round(cm.perplexity(0.278), 2) == 1.32
    assert cm.perplexity(math.log(4)) == pytest.approx(4.0)


CARD = """# Fine-tune run

| | |
|---|---|
| Base | `org/model`, revision `abc123`, bf16 |
| Method | LoRA r=16, alpha 32, all linear layers (12.5M trainable of 1.23B), loss on completion |

## Losses

| Epoch | All | SciQ (en) | Thai (selfgen) |
|---|---|---|---|
| 0.5 | 0.400 | 0.500 | 0.300 |
| 1.00 | **0.250** | **0.300** | **0.150** |

Final perplexity: all 1.28, SciQ 1.35, Thai 1.16; token accuracy 95%. Training loss ended at
0.240 (mean over the run).

## Export

| File | Size |
|---|---|
| model.gguf | 2.50 GB |
"""


def test_parse_finetune_card():
    card = cm.parse_finetune_card(CARD)
    assert card["base_repo"] == "org/model" and card["base_revision"] == "abc123"
    assert card["r"] == 16
    assert card["targets"] == list(cm.ALL_LINEAR)
    assert card["claimed_trainable_m"] == 12.5 and card["claimed_total_b"] == 1.23
    assert card["eval_losses"] == {"All": 0.25, "SciQ (en)": 0.3, "Thai (selfgen)": 0.15}
    assert card["final_epoch"] == "1.00"
    assert card["train_loss"] == 0.24
    assert card["claimed_ppl"] == {"all": 1.28, "SciQ": 1.35, "Thai": 1.16}


def test_parse_finetune_card_missing_parts():
    assert cm.parse_finetune_card("# nothing here") == {}


# ---------------------------------------------------------------------------------------------
# Report pieces


def test_render_report_lists_sections_not_computed():
    text = cm.render_report({}, ["tokens: FileNotFoundError: no lessons"])
    assert text.startswith("# Course metrics")
    assert "## Not computed" in text and "tokens: FileNotFoundError" in text


def test_retrieval_lines_shows_map_equals_mrr():
    rows = []
    for method, ranks in (("bm25", [1, None, 5]), ("hybrid", [1, 2, 1])):
        m = cm.rank_metrics(ranks)
        rows.append({"method": method, "embedder": None if method == "bm25" else "e", **m,
                     "stored": {k: m[k] for k in ("recall@1", "recall@5", "recall@10",
                                                  "mrr@10")}})
    sweep = [{"depth": d, **cm.rank_metrics(r)} for d, r in ((10, [1, None, 5]),
                                                              (20, [1, 2, 5]))]
    result = {"x": {"label": "Toy", "n_questions": 3, "n_contexts": 9, "status": "ok",
                    "rows": rows, "depth": {"e": sweep}, "stored_depth": []}}
    text = "\n".join(cm.retrieval_lines(result))
    assert "| bm25 | - | 0.333 | 0.667 | 0.667 | 0.400 | 0.400 | 0.462 | 0.133 |" in text
    assert "10 -> 20" in text
    assert "differ from the stored benchmark results by at most 0.0e+00" in text


# ---------------------------------------------------------------------------------------------
# Input locations


def test_inputs_default_to_the_repository(monkeypatch):
    monkeypatch.delenv(cm.RUNS_ENV, raising=False)
    monkeypatch.delenv(cm.RETRIEVAL_CACHE_ENV, raising=False)
    args = cm.parse_args([])
    assert args.runs_dir == ROOT / "runs"
    assert args.retrieval_cache == ROOT / "data" / "cache" / "retrieval"


def test_inputs_follow_the_environment_and_the_flags(monkeypatch, tmp_path):
    monkeypatch.setenv(cm.RUNS_ENV, str(tmp_path / "runs"))
    monkeypatch.setenv(cm.RETRIEVAL_CACHE_ENV, str(tmp_path / "vectors"))
    args = cm.parse_args([])
    assert args.runs_dir == tmp_path / "runs"
    assert args.retrieval_cache == tmp_path / "vectors"
    args = cm.parse_args(["--runs-dir", str(tmp_path / "other"),
                          "--retrieval-cache", str(tmp_path / "cache")])
    assert args.runs_dir == tmp_path / "other"
    assert args.retrieval_cache == tmp_path / "cache"


def test_missing_stored_results_are_reported_without_machine_paths(monkeypatch, tmp_path):
    out = tmp_path / "report.md"
    status = cm.main(["--sections", "retrieval", "--runs-dir", str(tmp_path / "runs"),
                      "--retrieval-cache", str(tmp_path / "vectors"), "--out", str(out)])
    text = out.read_text(encoding="utf-8")
    assert status == 1
    assert "## Not computed" in text and "<runs>" in text
    assert str(tmp_path) not in text
