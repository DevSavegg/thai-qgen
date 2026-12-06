"""
One-line summaries of a job's stages and of how a lesson file was read, shared by the `qgen`
command (the stage timing table) and the JSON API (the inspector).

describe_stage turns one StageTrace into its key numbers (chunks, tokens, calls, pass counts,
model load seconds); format_trace lays the whole trace out as a table; describe_extraction says how
each PDF page was read (text layer, OCR, empty) and which Thai repairs ran.
"""

from __future__ import annotations

from typing import Any

from qgen.pipeline import StageTrace
from qgen.schema import QuestionType


def format_trace(trace: list[StageTrace]) -> str:
    """
    Formats the stage timing table.

    @param trace the job's stages
    @return a table with seconds, share of the total, and the key numbers of each stage
    """
    total = sum(stage.seconds for stage in trace) or 1e-9
    width = max([10, *(len(stage.name) for stage in trace)])
    lines = [f"{'stage':<{width}} {'seconds':>8} {'share':>6}  details"]
    for stage in trace:
        lines.append(f"{stage.name:<{width}} {stage.seconds:>8.2f} {stage.seconds / total:>6.0%}  "
                     f"{describe_stage(stage)}")
    lines.append(f"{'total':<{width}} {total:>8.2f}")
    return "\n".join(lines)


def describe_stage(stage: StageTrace) -> str:
    """
    @param stage one stage of a job
    @return its key numbers in one line
    """
    info = stage.info
    if stage.name == "extract":
        pages = f", {info['pages']} pages" if info.get("pages") else ""
        if info.get("slides"):
            pages += " (slides)"
        if info.get("ocr_pages"):
            pages += (f", {info['ocr_pages']} by OCR ({info.get('ocr_model')}, "
                      f"{info.get('ocr_seconds', 0):.1f} s)")
        if info.get("empty_pages"):
            pages += f", {info['empty_pages']} empty"
        upload = " (read at upload)" if info.get("at_upload") else ""
        return f"{info.get('format')}, {info.get('chars', 0):,} chars{pages}{upload}"
    if stage.name == "normalize":
        detected = "" if info["lang_given"] else " (detected)"
        return f"{info['lang']}{detected}, {info['chars']:,} chars"
    if stage.name == "chunk":
        return (f"{info['chunks']} chunks, tokens {info['tokens_min']}/"
                f"{info['tokens_mean']:.0f}/{info['tokens_max']} min/mean/max")
    if stage.name == "retrieve":
        if "error" in info:
            return f"failed: {info['error']}"
        if info.get("source") == "caller":
            return f"weights from the library search, {info['chunks_used']} chunks"
        if "hits" in info:  # a topic job across lessons (qgen.rag)
            top = ", ".join(f"{h['chunk_id']} {h['score']:.3f}" for h in info["hits"][:3])
            return (f"{info['mode_used']} over {info['n_chunks']} chunks"
                    f"{' with ' + info['embedder'] if info.get('embedder') else ''}, top: {top}")
        top = ", ".join(f"{r['chunk']} {r['score']:.3f}" for r in info["ranking"][:3])
        return f"{info['embedder']} {info.get('mode', 'dense')}, top: {top}"
    if stage.name.startswith("lesson "):
        summary = info["summary"]
        return (f"{info['items']} items on {info['chunks_weighted']} chunks: "
                f"{summary['n_passed']}/{summary['n_planned']} passed")
    if stage.name == "merge":
        return (f"{info['items']} items from {info['lessons']} lessons, "
                f"{info.get('new_duplicates', 0)} new duplicates, {info['passed']} pass")
    if stage.name == "plan" and info.get("question_style") == "scenario":
        note = f"; {info['note']}" if info.get("note") else ""
        return (f"{info['scenarios']} scenarios ({info['source']}) of {info['per_scenario']} "
                f"questions, {info['slots']} slots{note}")
    if stage.name in ("scenario", "scenario-retry"):
        failed = f", {info['failed_calls']} failed" if info.get("failed_calls") else ""
        passed = f"; {info['passed']} pass" if "passed" in info else ""
        again = (f", {info['regenerated']} regenerated" if "regenerated" in info
                 else f", {info.get('kept_new', 0)} new versions kept")
        return (f"{info['model']}: {info['calls']} calls{failed}, prompt {info['prompt_tokens']:,} + "
                f"completion {info['completion_tokens']:,} tokens{again}{passed}")
    if stage.name == "plan":
        types = info.get("types") or {}
        mix = (" (" + ", ".join(f"{name} {n}" for name, n in types.items()) + ")"
               if len(types) > 1 or any(name != QuestionType.SINGLE for name in types) else "")
        note = f"; {info['note']}" if info.get("note") else ""
        return (f"{info['strategy']}, {info['slots']} slots{mix} on {info['chunks_covered']} "
                f"chunks{note}")
    if stage.name == "generate":
        return _describe_generation(info)
    if stage.name == "check":
        return _describe_check(info)
    if stage.name.startswith("repair"):
        return (f"{len(info['slots'])} slots: {_describe_generation(info['generate'])}; "
                f"{_describe_check(info['check'])}; improved {info['improved']}, "
                f"passing {info['passing_after']}")
    return ""


def _describe_generation(info: dict[str, Any]) -> str:
    """
    @param info generation info (qgen.pipeline.generation_info)
    @return calls, tokens, speed, load time and schema pass count in one line
    """
    speed = f"{info['tokens_per_s']:.1f} tok/s" if info.get("tokens_per_s") else "- tok/s"
    failed = f", {info['failed_calls']} failed" if info["failed_calls"] else ""
    return (f"{info['model']}: {info['calls']} calls{failed}, prompt {info['prompt_tokens']:,} + "
            f"out {info['completion_tokens']:,} tok, {speed}, load {info['load_s']:.1f} s, "
            f"valid {info['items_valid']}/{info['items_requested']}")


def _describe_check(info: dict[str, Any]) -> str:
    """
    @param info check info from the pipeline
    @return models, pass count and verifier time in one line
    """
    stats = info["stats"]
    verifier = (f", verifier {stats['verifier_calls']} calls {stats['verifier_wall_s']:.1f} s "
                f"(load {stats['verifier_load_s']:.1f} s)") if stats["verifier_calls"] else ""
    return (f"{info['verifier'] or 'no verifier'} + {info['embedder'] or 'no embedder'}: "
            f"{info['items_passed']}/{info['items_in']} passed{verifier}")


def describe_extraction(info: dict[str, Any]) -> list[str]:
    """
    @param info a LoadedLesson's info (or a library lesson's stored extraction)
    @return lines saying how a PDF's pages were read: page counts by method with the OCR time
            and model, the OCR pages, the pages OCR could read when it was off, and the Thai
            repairs; [] for files without pages
    """
    if not info.get("pages"):
        return []
    deck = " (slide deck)" if info.get("slides") else ""
    line = (f"{info['pages']} pages{deck}: {info.get('text_pages', 0)} text layer, "
            f"{info.get('ocr_pages', 0)} OCR, {info.get('empty_pages', 0)} empty")
    pages = info.get("page_info") or []
    read = [page for page in pages if page.get("ocr_seconds") is not None]
    if read:
        line += (f"; OCR read {len(read)} pages in {info.get('ocr_seconds', 0):.1f} s with "
                 f"{info.get('ocr_model') or read[0].get('model') or '?'}")
    lines = [line]
    ocr_numbers = [page["number"] for page in pages if page.get("method") == "ocr"]
    if ocr_numbers:
        lines.append("text from OCR on pages " + _number_ranges(ocr_numbers))
    candidates = info.get("ocr_candidates") or []
    if info.get("ocr") == "never" and candidates:
        lines.append(f"{len(candidates)} pages show pictures with almost no text layer: "
                     "--ocr auto would read them")
    repairs = info.get("repairs") or {}
    if repairs:
        names = {"sara_am": "SARA AM put back", "sara_aa": "SARA AA put back",
                 "aa_space": "gaps before SARA AA closed", "mark_space": "gaps after vowels closed",
                 "glyphs": "unmapped glyphs restored"}
        lines.append("Thai repairs: " + ", ".join(f"{count} {names.get(kind, kind)}"
                                                  for kind, count in repairs.items()))
    return lines


def _number_ranges(numbers: list[int]) -> str:
    """
    @param numbers ascending page numbers
    @return them as ranges, e.g. "2-4, 9, 11-12"
    """
    ranges: list[list[int]] = []
    for number in numbers:
        if ranges and number == ranges[-1][1] + 1:
            ranges[-1][1] = number
        else:
            ranges.append([number, number])
    return ", ".join(str(a) if a == b else f"{a}-{b}" for a, b in ranges)
