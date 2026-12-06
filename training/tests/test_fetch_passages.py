"""
Tests for training/fetch_passages.py: polite HTTP, the test-set exclusion rules, discovery and
the resumable fetch phase. No network: every request goes to an httpx.MockTransport.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from urllib.parse import parse_qs

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "training"))

import fetch_lessons  # noqa: E402
import fetch_passages as fp  # noqa: E402


class FakeClock:
    """A clock that only moves when the code under test sleeps."""

    def __init__(self) -> None:
        self.now = 100.0
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def polite(handler, clock: FakeClock, **kwargs) -> fp.PoliteTransport:
    return fp.PoliteTransport(httpx.MockTransport(handler), clock=clock.clock, sleep=clock.sleep, **kwargs)


def query_of(request: httpx.Request) -> dict[str, str]:
    return {k: v[0] for k, v in parse_qs(request.url.query.decode()).items()}


# --- PoliteTransport ---------------------------------------------------------------------------


def test_requests_are_spaced_by_the_rate_cap():
    clock = FakeClock()
    sent_at: list[float] = []

    def handler(request):
        sent_at.append(clock.now)
        return httpx.Response(200, json={})

    with httpx.Client(transport=polite(handler, clock, max_per_second=2.0)) as http:
        for _ in range(4):
            http.get("https://th.wikipedia.org/w/api.php")
    gaps = [b - a for a, b in zip(sent_at, sent_at[1:])]
    assert gaps == pytest.approx([0.5, 0.5, 0.5])


def test_retries_503_and_honours_retry_after():
    clock = FakeClock()
    answers = iter([httpx.Response(503, headers={"Retry-After": "7"}), httpx.Response(429),
                    httpx.Response(200, json={"ok": True})])
    transport = polite(lambda request: next(answers), clock, backoff_base_s=1.0)
    with httpx.Client(transport=transport) as http:
        response = http.get("https://en.wikipedia.org/w/api.php")
    assert response.json() == {"ok": True}
    assert transport.retries == 2 and transport.requests_sent == 3
    assert 7.0 in clock.sleeps  # Retry-After beat the 1 s backoff
    assert 2.0 in clock.sleeps  # second retry: 1 s doubled


def test_returns_last_error_response_when_retries_run_out():
    clock = FakeClock()
    transport = polite(lambda request: httpx.Response(502), clock, max_retries=2)
    with httpx.Client(transport=transport) as http:
        assert http.get("https://en.wikipedia.org/w/api.php").status_code == 502
    assert transport.requests_sent == 3


def test_connection_errors_are_retried_then_raised():
    clock = FakeClock()

    def handler(request):
        raise httpx.ConnectError("down", request=request)

    transport = polite(handler, clock, max_retries=3, backoff_base_s=1.0, backoff_max_s=3.0)
    with httpx.Client(transport=transport) as http, pytest.raises(httpx.ConnectError):
        http.get("https://en.wikipedia.org/w/api.php")
    assert transport.requests_sent == 4
    assert [s for s in clock.sleeps if s >= 1.0] == [1.0, 2.0, 3.0]  # doubled, then capped


def test_retry_after_ignores_http_dates():
    assert fp.retry_after_s(httpx.Response(429, headers={"Retry-After": "12"})) == 12.0
    assert fp.retry_after_s(httpx.Response(429, headers={"Retry-After": "Wed, 21 Oct 2026 07:28:00 GMT"})) is None
    assert fp.retry_after_s(httpx.Response(429)) is None


# --- api_query ---------------------------------------------------------------------------------


def test_api_query_follows_continuation_and_merges_pages():
    responses = iter([
        {"continue": {"llcontinue": "1|x", "continue": "||"},
         "query": {"normalized": [{"from": "dna", "to": "DNA"}],
                   "pages": [{"pageid": 1, "title": "DNA", "langlinks": [{"lang": "th", "title": "ดีเอ็นเอ"}]}]}},
        {"query": {"pages": [{"pageid": 1, "title": "DNA", "redirects": [{"pageid": 9, "title": "Dna"}]}]}},
    ])
    seen: list[dict] = []

    def handler(request):
        seen.append(query_of(request))
        return httpx.Response(200, json=next(responses))

    with httpx.Client(transport=httpx.MockTransport(handler)) as http:
        result = fp.api_query(http, "en", {"titles": "dna"})
    assert seen[1]["llcontinue"] == "1|x" and seen[1]["titles"] == "dna"
    assert result.resolve("dna") == "DNA"
    [page] = result.pages
    assert page["langlinks"][0]["title"] == "ดีเอ็นเอ" and page["redirects"][0]["title"] == "Dna"


def test_api_query_raises_on_api_error():
    def handler(request):
        return httpx.Response(200, json={"error": {"code": "badvalue", "info": "nope"}})

    with httpx.Client(transport=httpx.MockTransport(handler)) as http, pytest.raises(fp.WikiApiError):
        fp.api_query(http, "en", {"titles": "x"})


# --- exclusion rules ---------------------------------------------------------------------------


def make_exclusions() -> fp.TestExclusions:
    entries = [
        fp.ExclusionEntry("en", "Cell (biology)", "test", "en-cell"),
        fp.ExclusionEntry("en", "Biological cell", "test-redirect", "en-cell"),
        fp.ExclusionEntry("en", "Newton's laws of motion", "test", "en-newton"),
        fp.ExclusionEntry("en", "Earth I", "test-redirect", "en-moon"),
        fp.ExclusionEntry("th", "เซลล์ (ชีววิทยา)", "counterpart", "en-cell"),
        fp.ExclusionEntry("th", "แม่เหล็ก", "test", "th-magnet"),
        fp.ExclusionEntry("th", "ระบบนิเวศ", "test", "th-ecosystem"),
    ]
    return fp.TestExclusions(entries, {"en": {4230: "en-cell"}, "th": {19300: "en-cell"}})


def test_exact_matches_by_page_id_title_redirect_and_counterpart():
    ex = make_exclusions()
    assert "page id" in ex.match("en", 4230, "Whatever", None)
    assert ex.match("en", None, "cell_(Biology)", None) == "test of en-cell"
    assert ex.match("en", None, "Biological  cell", None) == "test-redirect of en-cell"
    assert "counterpart" in ex.match("en", 1, "Unrelated title", "เซลล์ (ชีววิทยา)")


def test_near_duplicate_titles_are_excluded():
    ex = make_exclusions()
    assert "similar" in ex.match("en", 1, "Newtons law of motion", None)
    assert "contain" in ex.match("en", 2, "Laws of motion", None)
    assert "contain" in ex.match("th", 3, "ระบบนิเวศป่าไม้", None)  # forest ecosystem


def test_related_but_different_titles_are_kept():
    ex = make_exclusions()
    assert ex.match("en", 1, "Cell membrane", None) is None  # "cell" is too small a share
    assert ex.match("en", 2, "Earth", None) is None  # redirects don't feed the fuzzy rules
    assert ex.match("th", 3, "เหล็ก", None) is None  # iron is a substring of magnet, not a word of it


def test_core_title_drops_trailing_qualifier():
    assert fp.core_title("Cell (biology)") == "cell"
    assert fp.core_title("(biology)") == "(biology)"


def test_build_test_exclusions_collects_redirects_and_counterparts():
    def handler(request):
        q = query_of(request)
        lang = request.url.host.split(".")[0]
        titles = q["titles"].split("|")
        if lang == "en" and "langlinks" in q["prop"]:
            return httpx.Response(200, json={"query": {
                "redirects": [{"from": "Cell", "to": "Cell (biology)"}],
                "pages": [{"pageid": 4230, "title": "Cell (biology)",
                           "redirects": [{"pageid": 5, "title": "Biological cell"}],
                           "langlinks": [{"lang": "th", "title": "เซลล์ (ชีววิทยา)"}]}]}})
        if lang == "th" and titles == ["เซลล์ (ชีววิทยา)"]:
            return httpx.Response(200, json={"query": {"pages": [
                {"pageid": 19300, "title": "เซลล์ (ชีววิทยา)", "redirects": [{"pageid": 6, "title": "เซลล์สิ่งมีชีวิต"}]}]}})
        return httpx.Response(200, json={"query": {"pages": [{"title": t, "missing": True} for t in titles]}})

    topics = [{"id": "en-cell", "lang": "en", "title": "Cell"}]
    with httpx.Client(transport=httpx.MockTransport(handler)) as http:
        ex, warnings = fp.build_test_exclusions(http, topics)
    assert warnings == []
    kinds = {(e.lang, e.title): e.kind for e in ex.entries}
    assert kinds[("en", "Cell (biology)")] == "test"
    assert kinds[("en", "Biological cell")] == "test-redirect"
    assert kinds[("th", "เซลล์ (ชีววิทยา)")] == "counterpart"
    assert kinds[("th", "เซลล์สิ่งมีชีวิต")] == "counterpart-redirect"
    assert ex.pageids == {"th": {19300: "en-cell"}, "en": {4230: "en-cell"}}


# --- discovery ---------------------------------------------------------------------------------


def page(pageid, title, length=50_000, ns=0, **extra):
    return {"ns": ns, "pageid": pageid, "title": title, "length": length, "redirect": False,
            "disambiguation": False, "counterpart": None, **extra}


class FakeListings:
    """Stands in for ListingCache with fixed category contents."""

    def __init__(self, categories: dict[str, list[dict]], searches: dict[str, list[dict]] | None = None):
        self.categories = categories
        self.searches = searches or {}
        self.opened: list[str] = []

    def category(self, category):
        self.opened.append(category)
        return self.categories.get(category, [])

    def search(self, query):
        self.opened.append(f"search:{query}")
        return self.searches.get(query, [])


def test_discover_filters_dedups_and_interleaves(monkeypatch):
    monkeypatch.setattr(fp, "SUBJECTS", {
        "biology": {"en": fp.SubjectSources(2, ("Category:A", "Category:B"))},
        "chemistry": {"en": fp.SubjectSources(1, ("Category:C",))},
    })
    monkeypatch.setattr(fp, "POOL_FACTOR", 100)
    listings = FakeListings({
        "Category:A": [page(1, "Alpha", 30_000), page(2, "Beta", 90_000), page(3, "Short", 500),
                       page(4, "Redir", redirect=True), page(5, "Dab", disambiguation=True),
                       page(6, "List of things"), page(7, "Cell (biology)"),
                       page(50, "Category:Sub", ns=14), page(51, "Category:Living people", ns=14),
                       page(52, "Category:Cells", ns=14)],
        "Category:B": [page(8, "Gamma", 40_000), page(2, "Beta", 90_000)],
        "Category:Sub": [page(9, "Delta")],
        "Category:C": [page(8, "Gamma", 40_000), page(10, "Epsilon")],
    })
    found = fp.discover(listings, make_exclusions(), "en")
    assert [c.title for c in found.pools["biology"]] == ["Beta", "Gamma", "Alpha", "Delta"]
    assert [c.title for c in found.pools["chemistry"]] == ["Epsilon"]  # Gamma went to biology first
    assert "Category:Living people" not in listings.opened
    excluded = {c.title: reason for _, c, reason in found.excluded}
    assert set(excluded) == {"Cell (biology)", "Category:Cells"}
    assert found.sources["biology"]["subcategories"] == 1


def test_discover_stops_opening_sources_once_the_pool_is_big_enough(monkeypatch):
    monkeypatch.setattr(fp, "SUBJECTS", {"biology": {"en": fp.SubjectSources(1, ("Category:A",), ("cells",))}})
    monkeypatch.setattr(fp, "POOL_FACTOR", 2)
    listings = FakeListings({"Category:A": [page(1, "Alpha"), page(2, "Beta"), page(50, "Category:Sub", ns=14)]})
    found = fp.discover(listings, make_exclusions(), "en")
    assert len(found.pools["biology"]) == 2
    assert listings.opened == ["Category:A"]


def test_discover_prefers_pages_with_a_counterpart_where_configured(monkeypatch):
    monkeypatch.setattr(fp, "SUBJECTS", {"biology": {"en": fp.SubjectSources(1, ("Category:A",)),
                                                     "th": fp.SubjectSources(1, ("Category:A",))}})
    monkeypatch.setattr(fp, "PREFER_COUNTERPART", {"en": True, "th": False})
    pages = [page(1, "Niche", 90_000), page(2, "Core", 20_000, counterpart="แกน")]
    listings = FakeListings({"Category:A": pages})
    assert [c.title for c in fp.discover(listings, make_exclusions(), "en").pools["biology"]] == ["Core", "Niche"]
    assert [c.title for c in fp.discover(listings, make_exclusions(), "th").pools["biology"]] == ["Niche", "Core"]


def test_interleave_round_robins():
    a = [fp.Candidate("en", i, f"a{i}", 1, "s", "A", None) for i in range(3)]
    b = [fp.Candidate("en", 10 + i, f"b{i}", 1, "s", "B", None) for i in range(1)]
    assert [c.title for c in fp.interleave([a, b])] == ["a0", "b0", "a1", "a2"]


# --- passages ----------------------------------------------------------------------------------


def raw_article(n_sections: int, section_chars: int, thai: bool = False) -> str:
    word = "ก" if thai else "a"
    body = (word * 9 + " ") * (section_chars // 10)
    return "\n".join(f"{body}\n\n== Section {i} ==" for i in range(n_sections)) + f"\n{body}"


def test_passage_text_uses_the_passage_budget_and_restores_the_lesson_budget():
    saved = dict(fetch_lessons.MAX_CHARS)
    text = fp.passage_text("Title", raw_article(30, 1000), "en")
    assert 10_000 < len(text) <= fp.MAX_PASSAGE_CHARS
    assert fetch_lessons.MAX_CHARS == saved


def test_thai_letter_share():
    assert fp.thai_letter_share("แมว cat") == pytest.approx(0.5)  # 3 Thai letters, 3 Latin
    assert fp.thai_letter_share("น้ำ") == 1.0  # the tone mark is not a letter
    assert fp.thai_letter_share("123 !!") == 0.0


def test_make_passage_rejects_short_and_untranslated_pages():
    ex = make_exclusions()
    cand = fp.Candidate("th", 77, "หน้า", 50_000, "biology", "หมวดหมู่:ชีววิทยา", None)
    short = {"title": "หน้า", "url": "u", "raw": "สั้น"}
    record, reason = fp.make_passage(cand, short, ex)
    assert record is None and reason.startswith("only ")
    english = {"title": "หน้า", "url": "u", "raw": raw_article(5, 1000)}
    record, reason = fp.make_passage(cand, english, ex)
    assert record is None and reason.startswith("Thai letter share")
    thai = {"title": "หน้า", "url": "u", "raw": raw_article(5, 1000, thai=True)}
    record, reason = fp.make_passage(cand, thai, ex)
    assert reason is None
    assert record["id"] == "th-77" and record["category"] == "biology" and record["pageid"] == 77
    assert record["chars"] == len(record["text"]) and record["license"] == fetch_lessons.LICENSE


def test_make_passage_rechecks_a_renamed_page():
    cand = fp.Candidate("en", 77, "Old name", 50_000, "biology", "Category:A", None)
    renamed = {"title": "Cell (biology)", "url": "u", "raw": raw_article(5, 1000)}
    record, reason = fp.make_passage(cand, renamed, make_exclusions())
    assert record is None and "overlaps the test set" in reason


@pytest.fixture
def passage_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(fp, "PASSAGE_DIR", tmp_path)
    monkeypatch.setattr(fp, "CACHE_DIR", tmp_path / "_cache")
    monkeypatch.setattr(fp, "REJECTED_LOG", tmp_path / "_cache" / "rejected.tsv")
    monkeypatch.setattr(fp, "MANIFEST", tmp_path / "MANIFEST.tsv")
    return tmp_path


def extract_server(articles: dict[str, str], hits: list[str]):
    def handler(request):
        title = query_of(request)["titles"]
        hits.append(title)
        return httpx.Response(200, json={"query": {"pages": [
            {"pageid": 1, "title": title, "fullurl": f"https://en.wikipedia.org/wiki/{title}",
             "extract": articles[title]}]}})
    return handler


def test_fill_meets_quotas_tops_up_and_resumes(passage_dir, monkeypatch):
    monkeypatch.setattr(fp, "SUBJECTS", {
        "biology": {"en": fp.SubjectSources(2, ())},
        "chemistry": {"en": fp.SubjectSources(2, ())},
    })
    long_text, short_text = raw_article(8, 1000), "too short"
    articles = {"B1": long_text, "B2": short_text, "B3": long_text, "B4": long_text, "C1": long_text}
    pools = {
        "biology": [fp.Candidate("en", i, f"B{i}", 50_000, "biology", "Category:A", None) for i in (1, 2, 3, 4)],
        "chemistry": [fp.Candidate("en", 11, "C1", 50_000, "chemistry", "Category:C", None)],
    }
    discovery = fp.Discovery(pools=pools, excluded=[], sources={}, errors=[])
    hits: list[str] = []
    with httpx.Client(transport=httpx.MockTransport(extract_server(articles, hits))) as http:
        stats = fp.fill(http, "en", discovery, make_exclusions())
        # chemistry runs dry at 1, so biology tops the language total up to 4
        assert (stats.written, stats.rejected) == (4, 1)
        assert hits == ["B1", "B2", "B3", "C1", "B4"]
        records = fp.write_manifest()
        assert sorted(r["id"] for r in records) == ["en-1", "en-11", "en-3", "en-4"]
        assert (passage_dir / "MANIFEST.tsv").read_text(encoding="utf-8").startswith("id\tlang\tcategory")
        on_disk = json.loads((passage_dir / "en-3.json").read_text(encoding="utf-8"))
        assert on_disk["category"] == "biology" and on_disk["text"].startswith("# B3")

        hits.clear()
        again = fp.fill(http, "en", discovery, make_exclusions())
        assert (again.written, again.rejected, hits) == (0, 0, [])  # nothing refetched


def test_prune_removes_passages_that_now_overlap_the_test_set(passage_dir):
    fp.write_json(passage_dir / "en-4230.json", {"id": "en-4230", "lang": "en", "pageid": 4230,
                                                 "title": "Cell (biology)", "category": "biology"})
    fp.write_json(passage_dir / "en-5.json", {"id": "en-5", "lang": "en", "pageid": 5,
                                              "title": "Mitochondrion", "category": "biology"})
    removed = fp.prune_overlapping(make_exclusions())
    assert len(removed) == 1 and removed[0].startswith("en-4230")
    assert sorted(p.name for p in passage_dir.glob("*.json")) == ["en-5.json"]
