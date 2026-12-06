"""
The built web app on the API's origin (qgen_api.spa): its files and their cache rules, the page
every app path falls back to with its Content-Security-Policy, the practice pages' robots header,
the notice when the app is not built, and the security headers on errors. Offline: the dist
folder is a small one made in a temp folder, and no model runs.
"""

from __future__ import annotations

import pytest
import uvicorn
from fastapi.testclient import TestClient
from fixtures.app import problem
from signin import sign_in_owner

import qgen_api.health as health
from qgen_api.server import create_app, serve
from qgen_api.spa import APP_CSP, IMMUTABLE, NOT_BUILT, ROBOTS

INDEX = "<!doctype html><title>app</title><div id=root></div>"
"""The fake build's index.html."""

SECRET = "outside the dist folder"
"""A file next to dist that no request may read."""

SECURITY_HEADERS = {"x-content-type-options": "nosniff", "referrer-policy": "same-origin",
                    "x-frame-options": "DENY"}
"""Headers every response carries."""


@pytest.fixture
def dist(tmp_path):
    """A small build: index.html, a hashed script, a font and a root file."""
    folder = tmp_path / "dist"
    (folder / "assets").mkdir(parents=True)
    (folder / "fonts").mkdir()
    (folder / "index.html").write_text(INDEX, encoding="utf-8")
    (folder / "assets" / "index-3f2a.js").write_text("console.log(1)", encoding="utf-8")
    (folder / "fonts" / "body.woff2").write_bytes(b"wOF2font")
    (folder / "mark.svg").write_text("<svg xmlns='http://www.w3.org/2000/svg'/>",
                                     encoding="utf-8")
    (tmp_path / "secret.txt").write_text(SECRET, encoding="utf-8")
    return folder


def site_of(store, fakes, folder, **kwargs):
    """
    @param store the library
    @param fakes the fake clients
    @param folder the dist folder (it need not exist)
    @param kwargs TestClient options
    @return a signed-out TestClient on an app serving that folder (enter it with `with`)
    """
    app = create_app(store, clients=fakes, start_worker=False, dist=folder)
    return TestClient(app, **kwargs)


@pytest.fixture
def site(no_real_servers, store, fakes, dist):
    """A signed-out browser on an app serving the small build."""
    with site_of(store, fakes, dist) as browser:
        yield browser


def test_hashed_assets_and_fonts_are_kept_for_a_year(site):
    script = site.get("/assets/index-3f2a.js")
    assert script.status_code == 200 and script.text == "console.log(1)"
    assert script.headers["cache-control"] == IMMUTABLE
    font = site.get("/fonts/body.woff2")
    assert font.content == b"wOF2font" and font.headers["cache-control"] == IMMUTABLE
    assert "max-age=31536000" in IMMUTABLE and "immutable" in IMMUTABLE


def test_files_at_the_root_of_the_build_are_checked_again_each_time(site):
    mark = site.get("/mark.svg")
    assert mark.status_code == 200 and mark.headers["cache-control"] == "no-cache"
    assert mark.headers["x-content-type-options"] == "nosniff"


@pytest.mark.parametrize("path", ["/", "/lessons", "/sets/3/edit", "/admin", "/index.html",
                                  "/assets/missing.js", "/signup?code=abc"])
def test_every_app_path_falls_back_to_the_page_with_no_store_and_the_full_csp(site, path):
    page = site.get(path)
    assert page.status_code == 200 and page.text == INDEX
    assert page.headers["content-type"].startswith("text/html")
    assert page.headers["cache-control"] == "no-store"
    assert page.headers["content-security-policy"] == APP_CSP
    assert "x-robots-tag" not in page.headers
    for name, value in SECURITY_HEADERS.items():
        assert page.headers[name] == value


def test_head_answers_like_get_without_a_body(site):
    head = site.head("/lessons")
    assert head.status_code == 200 and head.content == b""
    assert head.headers["cache-control"] == "no-store"


@pytest.mark.parametrize("path", ["/p/abc123", "/p/abc123/", "/p"])
def test_practice_pages_ask_search_engines_to_stay_away(site, path):
    page = site.get(path)
    assert page.text == INDEX and page.headers["x-robots-tag"] == ROBOTS


def test_the_page_csp_names_no_other_origin():
    allowed = {"'self'", "'none'", "'unsafe-inline'", "data:", "blob:"}
    directives = dict(part.strip().split(" ", 1) for part in APP_CSP.split(";"))
    assert directives["default-src"] == "'self'" and directives["script-src"] == "'self'"
    assert directives["frame-ancestors"] == "'none'" and directives["object-src"] == "'none'"
    for name, sources in directives.items():
        assert set(sources.split()) <= allowed, name


TRAVERSALS = ["/../secret.txt", "/%2e%2e/secret.txt", "/assets/../../secret.txt",
              "/assets/%2e%2e/%2e%2e/secret.txt", "/..%5csecret.txt", "/assets/..%2f..%2fsecret.txt"]
"""Paths that try to leave the dist folder."""


@pytest.mark.parametrize("path", TRAVERSALS)
def test_no_path_reads_a_file_outside_the_build(site, path):
    answer = site.get(path)
    assert SECRET not in answer.text
    assert answer.status_code in (200, 404)


def test_without_a_build_every_app_path_says_how_to_build_it(no_real_servers, store, fakes,
                                                             tmp_path):
    with site_of(store, fakes, tmp_path / "no-dist") as browser:
        for path in ("/", "/lessons", "/p/abc"):
            notice = browser.get(path)
            assert notice.status_code == 200 and notice.text == NOT_BUILT
            assert notice.headers["content-type"].startswith("text/plain")
            assert notice.headers["cache-control"] == "no-store"
        assert browser.get("/p/abc").headers["x-robots-tag"] == ROBOTS
        assert browser.get("/api/health").json()["status"] == "ok"  # the API still works


def test_the_build_folder_can_come_from_the_environment(no_real_servers, store, fakes, dist,
                                                        monkeypatch):
    monkeypatch.setenv("QGEN_WEB_DIST", str(dist))
    with TestClient(create_app(store, clients=fakes, start_worker=False)) as browser:
        assert browser.get("/lessons").text == INDEX


def test_serve_says_when_the_web_app_is_not_built(no_real_servers, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("QGEN_WEB_DIST", str(tmp_path / "no-dist"))
    started = []

    def run(app, **kwargs):
        with TestClient(app):  # the lifespan runs and ends, so the library closes
            started.append(kwargs["port"])

    monkeypatch.setattr(uvicorn, "run", run)
    serve(tmp_path / "library", port=8765)
    assert started == [8765]
    out = capsys.readouterr().out
    assert "The web app is not built: run npm run build in frontend/" in out


def test_unknown_api_paths_are_problems_never_the_page(site, dist):
    problem(site.get("/api/no-such-thing"), 401, "not_signed_in")  # signed out
    sign_in_owner(site)
    for answer in (site.get("/api/no-such-thing"), site.get("/api"), site.post("/lessons"),
                   site.delete("/api/lessons")):
        body = problem(answer, 404, "not_found")
        assert INDEX not in answer.text and body["instance"] == answer.request.url.path


def test_errors_carry_the_security_headers(site, store, fakes, dist, monkeypatch):
    missing = site.get("/api/no-such-thing")
    for name, value in SECURITY_HEADERS.items():
        assert missing.headers[name] == value
    assert missing.headers["cache-control"] == "no-store"
    assert missing.headers["content-security-policy"] == "frame-ancestors 'none'"

    def broken(*args, **kwargs):
        raise RuntimeError("a fault inside the server")

    monkeypatch.setattr(health, "inference_status", broken)
    with site_of(store, fakes, dist, raise_server_exceptions=False) as browser:
        failed = browser.get("/api/health")
    body = problem(failed, 500, "server_error")
    assert "a fault inside the server" not in failed.text and body["detail"]
    for name, value in SECURITY_HEADERS.items():
        assert failed.headers[name] == value
    assert failed.headers["cache-control"] == "no-store"
