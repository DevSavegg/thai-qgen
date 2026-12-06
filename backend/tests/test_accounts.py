"""
Tests for accounts and testers' spaces through the JSON API (qgen_api.accounts, qgen_api.access,
qgen_api.routes.auth, .account and .admin, qgen_api.spaces, qgen_api.limits, the worker's turns):
the owner's one-time setup, invites (valid, used, expired, revoked), the sign-up rules, sign-in
with its lockout, sessions (expiry, sliding, sign-out, revocation), owner-only routes, isolation
(tester A's lessons, sets, items, tasks and exports are out of tester B's reach), each tester
limit, the session state, the cookie's flags behind an https proxy, the security headers, and the
worker taking spaces in turn and resuming them after a restart. A FastAPI TestClient on a temp
library with the fake model clients of fixtures/app.py; Qdrant in memory; a clock the tests move.
No network, no GPU.

    uv run pytest backend/tests/test_accounts.py -q -p no:cacheprovider
"""

import hashlib
import logging
import sqlite3
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient
from fixtures.app import PLANTS, SOIL, Fakes, lesson_json, problem
from pdf_fixtures import FakeOcr, image_pdf
from signin import PASSWORD, make_tester, sign_in, sign_in_owner

from qgen_api.access import SESSION_COOKIE
from qgen_api.accounts import (
    WRONG_LOGIN,
    AccountError,
    Accounts,
    LoginRefused,
    check_password,
    check_username,
)
from qgen_api.limits import ENV_VARS, Limits
from qgen_api.presets import parse_job_spec
from qgen_api.problems import OWNER_ONLY, SIGN_IN_FIRST
from qgen_api.routes.auth import INVALID_LINK
from qgen_api.server import create_app
from qgen_api.spaces import MARKER
from qgen_api.views import PRIVACY_NOTE
from qgen_api.worker import INTERRUPTED
from qgen.library import DONE, FAILED, QUEUED, Library

NEW_PASSWORD = "a different long passphrase"

pytestmark = pytest.mark.usefixtures("no_real_servers")


class Clock:
    """The accounts store's clock, moved by the tests."""

    def __init__(self):
        self.moment = datetime.now(timezone.utc)

    def __call__(self):
        return self.moment

    def advance(self, **delta):
        self.moment += timedelta(**delta)


@pytest.fixture
def fakes():
    fakes = Fakes()
    # every page reads differently, so two uploads never make the same lesson
    fakes.ocr = FakeOcr(reply_for=lambda n: f"Notes {n}\n* Roots take up water and minerals, "
                                            f"part {n}. Leaves make sugar in light, part {n}.")
    return fakes


@pytest.fixture
def limits():
    return Limits()


@pytest.fixture
def app(store, index, fakes, limits, tmp_path):
    return create_app(store, index=index, clients=fakes, start_worker=False, limits=limits,
                      dist=tmp_path / "no-dist")


@pytest.fixture
def client(app):
    """The first browser, signed out, inside the app's lifespan."""
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def accounts(app, client) -> Accounts:
    return app.state.qgen.accounts


@pytest.fixture
def clock(accounts):
    clock = Clock()
    accounts.now = clock
    return clock


def browser(app, user=None, **kwargs):
    """Another browser on the running app: its own cookies (the lifespan is the client's)."""
    other = TestClient(app, **kwargs)
    if user is not None:
        sign_in(other, user)
    return other


def upload(browser_client, *files):
    response = browser_client.post("/api/lessons", files=[("files", f) for f in files])
    assert response.status_code == 200, response.text
    return response.json()["items"]


def run(app):
    return app.state.qgen.worker.run_pending()


def queue_job(library, lesson_id, n_items=1):
    """
    @return a whole-lesson job with the default preset, queued straight in a library as the
            composer would ask for it
    """
    spec = parse_job_spec({"mode": "lesson", "lesson_id": lesson_id, "n_items": n_items},
                          [lesson_id])
    return library.create_job(spec.kind(), spec.request())


def signed_in_as(browser_client):
    """@return the username a browser is signed in as, or None"""
    state = browser_client.get("/api/auth/session").json()
    return state["user"]["username"] if state["signed_in"] else None


def account(name, password=PASSWORD, code="", confirm=None):
    """@return a NewAccount body"""
    return {"code": code, "username": name, "password": password,
            "confirm": password if confirm is None else confirm}


# --- the owner's setup ------------------------------------------------------------------------


def test_setup_makes_the_owner_once_and_keeps_the_root_library_theirs(store, app, caplog):
    store.add_lesson(PLANTS, lesson_id="plants")  # there before accounts existed
    with caplog.at_level(logging.WARNING, logger="qgen_api.server"), TestClient(app) as client:
        accounts = app.state.qgen.accounts
        code = accounts.setup_code()
        assert f"/setup?code={code}" in caplog.text  # the one-time link is logged at startup
        state = client.get("/api/auth/session").json()
        assert state == {**state, "signed_in": False, "user": None, "setup_pending": True}
        invalid = problem(client.get("/api/auth/setup", params={"code": "wrong"}), 404,
                          "invalid_link")
        assert invalid["detail"] == INVALID_LINK
        assert problem(client.get("/api/auth/setup"), 404, "invalid_link")["detail"] == \
            INVALID_LINK  # no code, the same answer
        assert client.get("/api/auth/setup", params={"code": code}).json() == {"valid": True}
        short = problem(client.post("/api/auth/setup",
                                    json=account("Owner", "short", code=code)), 400,
                        "invalid_request")
        assert "at least 10 characters" in short["detail"] and short["field"] == "password"
        problem(client.post("/api/auth/setup", json=account("owner", code="wrong")), 404,
                "invalid_link")
        done = client.post("/api/auth/setup", json=account("Owner", code=code))
        assert done.status_code == 201 and done.json()["user"]["role"] == "owner"
        assert f"{SESSION_COOKIE}=" in done.headers["set-cookie"]
        assert client.get("/api/admin/users").status_code == 200  # signed in as the owner
        assert client.get("/api/lessons/plants").status_code == 200  # the root library: theirs
        problem(client.get("/api/auth/setup", params={"code": code}), 404, "invalid_link")
        [owner] = accounts.users()
        assert owner.username == "owner" and owner.is_owner and accounts.setup_code() is None
        assert client.get("/api/auth/session").json()["setup_pending"] is False
        stored = sqlite3.connect(accounts.path).execute(
            "SELECT password_hash FROM users").fetchone()[0]
        assert stored.startswith("$argon2id$v=19$m=65536,t=3,p=4$")  # PasswordHasher defaults
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="qgen_api.server"), TestClient(app):
        assert "setup?code=" not in caplog.text  # an owner exists: no link at the next start


# --- invites and sign-up ----------------------------------------------------------------------


def test_invites_work_once_and_until_they_expire_or_are_revoked(app, client, accounts, clock):
    sign_in_owner(client)
    made = client.post("/api/admin/invites", json={"note": "Reader", "days": 7})
    assert made.status_code == 201
    [invite] = accounts.invites()
    assert invite.note == "Reader" and made.json()["status"] == "unused"
    assert made.json()["link"] == f"http://testserver/signup?code={invite.code}"

    visitor = browser(app)
    assert visitor.get("/api/auth/signup", params={"code": invite.code}).json() == {
        "valid": True}
    rules = visitor.get("/api/auth/session").json()["rules"]
    assert rules["privacy_note"] == PRIVACY_NOTE and "stored on the host's computer" in \
        rules["privacy_note"]
    joined = visitor.post("/api/auth/signup", json=account("Reader", code=invite.code))
    assert joined.status_code == 201 and joined.json()["user"]["username"] == "reader"
    assert signed_in_as(visitor) == "reader"

    invalid = browser(app).get("/api/auth/signup", params={"code": "no-such-code"})
    problem(invalid, 404, "invalid_link")
    used = browser(app).get("/api/auth/signup", params={"code": invite.code})
    assert (used.status_code, used.json()["detail"]) == (404, invalid.json()["detail"])
    again = browser(app).post("/api/auth/signup", json=account("other", code=invite.code))
    problem(again, 404, "invalid_link")
    assert "other" not in [u.username for u in accounts.users()]

    short = accounts.create_invite(days=1)
    clock.advance(days=1, seconds=1)
    expired = browser(app).get("/api/auth/signup", params={"code": short.code})
    assert (expired.status_code, expired.json()["detail"]) == (404, INVALID_LINK)

    revoked = accounts.create_invite()
    reply = client.delete(f"/api/admin/invites/{revoked.id}")
    assert reply.status_code == 200 and reply.json()["status"] == "revoked"
    assert reply.json()["link"] is None
    gone = browser(app).get("/api/auth/signup", params={"code": revoked.code})
    assert (gone.status_code, gone.json()["detail"]) == (404, INVALID_LINK)

    listing = {i["id"]: i for i in client.get("/api/admin/invites").json()["items"]}
    assert listing[invite.id]["status"] == "used" and listing[invite.id]["used_by"] == "reader"
    assert listing[short.id]["status"] == "expired" and listing[revoked.id]["status"] == "revoked"
    assert all(i["link"] is None for i in listing.values())
    assert all(i.code is None for i in accounts.invites())  # no usable code left on file
    too_long = problem(client.post("/api/admin/invites", json={"days": 99}), 400,
                       "invalid_request")
    assert too_long["field"] == "days"
    problem(client.delete("/api/admin/invites/999"), 404, "not_found")


def test_signup_checks_the_username_and_password(app, client, accounts):
    kelvin = chr(0x212A) + "elvin"  # the Kelvin sign lower-cases to an ASCII "k"
    for bad in ("ab", "a" * 33, "reader one", "r" + chr(0xF3) + "w", "reader/one", "", kelvin):
        with pytest.raises(AccountError, match="3 to 32 characters"):
            check_username(bad)
    assert check_username("  Reader.Ja_1-2 ") == "reader.ja_1-2"
    for bad, message in [("short", "at least 10"), ("x" * 129, "at most 128"),
                         ("reader.ja_1-2", "can't be your username"),
                         ("Password123", "too easy"), ("qwertyuiop", "too easy"),
                         ("aaaaaaaaaa", "too easy"), ("abcdefghij", "too easy"),
                         ("9876543210", "too easy")]:
        with pytest.raises(AccountError, match=message):
            check_password(bad, "reader.ja_1-2")
    assert check_password("abc1" * 32, "reader") == "abc1" * 32  # 128 characters: the most
    wide = "".join(chr(0xFF00 + ord(ch) - 0x20) for ch in "wide") + " letters ok"
    assert check_password(wide, "reader") == "wide letters ok"  # NFKC: full-width letters

    invite = accounts.create_invite()
    visitor = browser(app)
    fields = account("Reader", code=invite.code)
    mismatch = visitor.post("/api/auth/signup", json={**fields, "confirm": PASSWORD + "!"})
    body = problem(mismatch, 400, "invalid_request")
    assert "not the same" in body["detail"] and body["field"] == "confirm"
    assert PASSWORD not in mismatch.text  # the password never comes back
    bad_name = problem(visitor.post("/api/auth/signup", json={**fields, "username": "no spaces"}),
                       400, "invalid_request")
    assert "3 to 32 characters" in bad_name["detail"] and bad_name["field"] == "username"
    common = visitor.post("/api/auth/signup", json={**fields, "password": "password123",
                                                    "confirm": "password123"})
    body = problem(common, 400, "invalid_request")
    assert "too easy to guess" in body["detail"] and body["field"] == "password"
    accounts.sign_up(accounts.create_invite().code, "reader", PASSWORD)
    taken = problem(visitor.post("/api/auth/signup", json={**fields, "username": "READER"}), 400,
                    "invalid_request")  # names are case-insensitive
    assert "taken" in taken["detail"] and taken["field"] == "username"
    assert accounts.invite_ok(invite.code)  # a refused try doesn't use the invite up
    ok = visitor.post("/api/auth/signup", json={**fields, "username": "Writer"})
    assert ok.status_code == 201 and not accounts.invite_ok(invite.code)
    problem(visitor.post("/api/auth/signup", json={**fields, "role": "owner"}), 400,
            "invalid_request")  # no field the contract does not name


# --- sign-in and its lockout -----------------------------------------------------------------


def test_login_succeeds_fails_alike_and_locks_after_five_failures(app, client, accounts, clock,
                                                                  monkeypatch):
    owner = accounts.create_owner(accounts.setup_code(), "owner", PASSWORD)
    tester = make_tester(client, "reader")
    home = {"X-Forwarded-For": "198.51.100.7, 10.0.0.1"}

    def login(name, password, headers=home):
        return browser(app).post("/api/auth/session",
                                 json={"username": name, "password": password}, headers=headers)

    class Spy:
        """The real hasher, noting which stored hash each check met."""

        def __init__(self, real):
            self.real, self.checked = real, []

        def verify(self, stored, password):
            self.checked.append(stored)
            return self.real.verify(stored, password)

        def __getattr__(self, name):
            return getattr(self.real, name)

    spy = Spy(accounts._hasher)
    monkeypatch.setattr(accounts, "_hasher", spy)
    wrong = problem(login("reader", "not the password"), 400, "wrong_login")
    unknown = problem(login("nobody", "not the password"), 400, "wrong_login")
    assert wrong["detail"] == unknown["detail"] == WRONG_LOGIN
    assert wrong["field"] is None  # nothing says which of the two was wrong
    assert len(spy.checked) == 2 and spy.checked[1] != spy.checked[0]  # a dummy hash for nobody
    assert spy.checked[1].startswith("$argon2id$")  # checked just as long as a real one

    ok = login("READER", PASSWORD)  # names are case-insensitive
    assert ok.status_code == 201 and ok.json()["user"]["username"] == "reader"
    assert f"{SESSION_COOKIE}=" in ok.headers["set-cookie"]

    # Five failures for one name, from five clients: the name is locked, wherever it's tried.
    guessers = [{"X-Forwarded-For": f"203.0.113.{n}"} for n in range(1, 6)]
    for headers in guessers:
        assert login("reader", "still wrong", headers=headers).status_code == 400
    elsewhere = {"X-Forwarded-For": "192.0.2.10"}
    locked = login("reader", PASSWORD, headers=elsewhere)  # the right password: the same refusal
    assert problem(locked, 400, "wrong_login")["detail"] == WRONG_LOGIN
    assert login("reader", PASSWORD).status_code == 400
    assert login("owner", PASSWORD, headers=elsewhere).status_code == 201  # other names aren't
    users = {u["user"]["id"]: u for u in browser(app, owner).get("/api/admin/users").json()[
        "items"]}
    assert users[tester.id]["status"] == "locked" and users[tester.id]["locked_until"]
    policy = client.get("/api/auth/session").json()["lock_policy"]
    assert policy == {"max_failures": 5, "window_minutes": 15, "lock_minutes": 15}
    clock.advance(minutes=15, seconds=1)
    assert login("reader", PASSWORD, headers=elsewhere).status_code == 201  # it lasts 15 minutes

    # Five failures from one client, over any names: that client is locked, for every name.
    for n in range(3):
        login(f"guess{n}", "wrong guess!")
    assert login("owner", PASSWORD).status_code == 201  # 3 (the first 2 are over 15 min old)
    login("guess3", "wrong guess!")
    login("guess4", "wrong guess!")
    assert login("owner", PASSWORD).status_code == 400  # 5 within 15 minutes: locked
    assert login("reader", PASSWORD).status_code == 400
    assert login("reader", PASSWORD, headers=elsewhere).status_code == 201
    assert login("reader", PASSWORD, headers={}).status_code == 201  # the peer counts without XFF

    # The owner's Unlock lifts the name's lock and those of the clients it failed from.
    for headers in guessers:
        login("reader", "wrong again", headers=headers)
    assert login("reader", PASSWORD, headers=elsewhere).status_code == 400
    unlocked = browser(app, owner).delete(f"/api/admin/users/{tester.id}/lock")
    assert unlocked.status_code == 200 and unlocked.json()["status"] == "active"
    assert login("reader", PASSWORD, headers=elsewhere).status_code == 201
    assert login("reader", PASSWORD).status_code == 201  # home's lock too: reader was refused there
    assert login("owner", PASSWORD).status_code == 201


# --- sessions --------------------------------------------------------------------------------


def test_sessions_slide_expire_end_and_are_revoked(app, client, accounts, clock):
    owner = sign_in_owner(client)
    tester = make_tester(client, "reader")
    first = browser(app)
    reply = first.post("/api/auth/session", json={"username": "reader", "password": PASSWORD})
    token = reply.cookies[SESSION_COOKIE]
    rows = sqlite3.connect(accounts.path).execute("SELECT token_hash FROM sessions").fetchall()
    assert (hashlib.sha256(token.encode()).hexdigest(),) in rows  # only the hash is kept
    assert all(token not in row[0] for row in rows)

    clock.advance(days=20)
    page = first.get("/api/lessons")
    assert page.status_code == 200 and f"{SESSION_COOKIE}=" in page.headers["set-cookie"]
    clock.advance(days=20)  # 40 days after signing in, 20 after the last use
    assert first.get("/api/lessons").status_code == 200
    clock.advance(days=30, seconds=1)
    problem(client.get("/api/lessons"), 401, "not_signed_in")  # unused 70 days: gone
    sign_in_owner(client)
    gone = problem(first.get("/api/lessons"), 401, "not_signed_in")
    assert gone["detail"] == SIGN_IN_FIRST
    assert signed_in_as(first) is None

    second, third = browser(app, tester), browser(app, tester)
    out = second.delete("/api/auth/session")
    assert out.status_code == 204
    assert f'{SESSION_COOKIE}=""' in out.headers["set-cookie"] or "Max-Age=0" in \
        out.headers["set-cookie"]
    stale = browser(app)
    stale.cookies.set(SESSION_COOKIE, second.cookies.get(SESSION_COOKIE) or token)
    assert stale.get("/api/lessons").status_code == 401
    assert third.get("/api/lessons").status_code == 200  # signing out ends that session only

    fourth = browser(app, tester)
    assert third.get("/api/account").json()["sessions"] == 2
    wrong = third.put("/api/account/password", json={"current": "nope nope nope",
                                                     "password": NEW_PASSWORD,
                                                     "confirm": NEW_PASSWORD})
    body = problem(wrong, 400, "invalid_request")
    assert "current password is not right" in body["detail"] and body["field"] == "current"
    changed = third.put("/api/account/password", json={"current": PASSWORD,
                                                       "password": NEW_PASSWORD,
                                                       "confirm": NEW_PASSWORD})
    assert changed.status_code == 204
    assert fourth.get("/api/lessons").status_code == 401  # the others end
    assert third.get("/api/lessons").status_code == 200  # the one that changed it stays
    assert third.get("/api/account").json()["sessions"] == 1
    with pytest.raises(LoginRefused):
        accounts.log_in("reader", PASSWORD, "test")
    assert accounts.log_in("reader", NEW_PASSWORD, "test")[0].id == tester.id

    disabled = client.patch(f"/api/admin/users/{tester.id}", json={"disabled": True})
    assert disabled.status_code == 200 and disabled.json()["status"] == "disabled"
    assert third.get("/api/lessons").status_code == 401  # every session ends
    refused = browser(app).post("/api/auth/session",
                                json={"username": "reader", "password": NEW_PASSWORD})
    assert problem(refused, 400, "wrong_login")["detail"] == WRONG_LOGIN
    enabled = client.patch(f"/api/admin/users/{tester.id}", json={"disabled": False})
    assert enabled.json()["status"] == "active"
    assert browser(app).post("/api/auth/session", json={"username": "reader",
                                                        "password": NEW_PASSWORD}
                             ).status_code == 201
    assert owner.is_owner


def test_signing_out_when_the_session_is_due_a_refresh_clears_the_cookie_once(app, client,
                                                                              clock):
    them = browser(app, make_tester(client, "reader"))
    clock.advance(minutes=2)  # past SESSION_REFRESH_S: this request would move the expiry
    out = them.delete("/api/auth/session")
    cookies = [c for c in out.headers.get_list("set-cookie") if c.startswith(SESSION_COOKIE)]
    assert len(cookies) == 1 and "Max-Age=0" in cookies[0]
    assert them.get("/api/lessons").status_code == 401
    assert them.delete("/api/auth/session").status_code == 204  # signed out already: still fine


def test_a_sign_in_checked_against_the_old_password_gets_no_session(client, accounts,
                                                                     monkeypatch):
    tester = make_tester(client, "reader")
    real = accounts._hasher

    class ChangedMeanwhile:
        """Checks the password, then lets a password change land before the session is made."""

        def verify(self, stored, password):
            ok = real.verify(stored, password)
            with accounts._write() as conn:
                conn.execute("UPDATE users SET password_hash = ? WHERE id = ?",
                             (real.hash(NEW_PASSWORD), tester.id))
            return ok

        def __getattr__(self, name):
            return getattr(real, name)

    monkeypatch.setattr(accounts, "_hasher", ChangedMeanwhile())
    with pytest.raises(LoginRefused):
        accounts.log_in("reader", PASSWORD, "test")
    monkeypatch.setattr(accounts, "_hasher", real)
    assert accounts.session_count(tester.id) == 0  # the change won
    user, token = accounts.log_in("reader", NEW_PASSWORD, "test")
    assert accounts.session(token).user.id == user.id == tester.id


def test_an_unexpected_error_still_gets_the_security_headers(app, client, monkeypatch):
    owner = sign_in_owner(client)

    def broken(user):
        raise RuntimeError("the space would not open")

    monkeypatch.setattr(app.state.qgen.spaces, "of", broken)
    reply = browser(app, owner, raise_server_exceptions=False).get("/api/lessons")
    body = problem(reply, 500, "server_error")
    assert "the space would not open" not in reply.text  # nothing of the error leaks
    assert body["instance"] == "/api/lessons"
    assert reply.headers["x-frame-options"] == "DENY"
    assert reply.headers["x-content-type-options"] == "nosniff"
    assert reply.headers["referrer-policy"] == "same-origin"
    assert reply.headers["cache-control"] == "no-store"
    assert reply.headers["content-security-policy"] == "frame-ancestors 'none'"


def test_a_password_reset_works_once_for_a_day_and_signs_out_everywhere(app, client, accounts,
                                                                        clock):
    sign_in_owner(client)
    tester = make_tester(client, "reader")
    signed_in = browser(app, tester)
    made = client.post(f"/api/admin/users/{tester.id}/password-resets")
    assert made.status_code == 201
    code = accounts.pending_resets()[tester.id].code
    assert made.json()["link"] == f"http://testserver/reset?code={code}"
    assert made.json()["username"] == "reader"
    [pending] = client.get("/api/admin/password-resets").json()["items"]
    assert pending["user_id"] == tester.id and pending["link"].endswith(code)
    users = {u["user"]["id"]: u for u in client.get("/api/admin/users").json()["items"]}
    assert users[tester.id]["reset"]["link"] == made.json()["link"]

    visitor = browser(app)
    assert visitor.get("/api/auth/reset", params={"code": code}).json() == {
        "valid": True, "username": "reader"}
    weak = problem(visitor.post("/api/auth/reset", json={"code": code, "password": "reader",
                                                         "confirm": "reader"}), 400,
                   "invalid_request")
    assert "at least 10" in weak["detail"] and weak["field"] == "password"
    done = visitor.post("/api/auth/reset", json={"code": code, "password": NEW_PASSWORD,
                                                 "confirm": NEW_PASSWORD})
    assert done.status_code == 200 and signed_in_as(visitor) == "reader"
    assert signed_in.get("/api/lessons").status_code == 401  # signed out
    invalid = browser(app).get("/api/auth/reset", params={"code": code})
    assert problem(invalid, 404, "invalid_link")["detail"] == INVALID_LINK  # once
    assert accounts.log_in("reader", NEW_PASSWORD, "test")[0].id == tester.id
    assert client.get("/api/admin/password-resets").json()["items"] == []

    later = accounts.issue_reset(tester.id)
    clock.advance(hours=24, seconds=1)
    problem(browser(app).get("/api/auth/reset", params={"code": later.code}), 404, "invalid_link")
    with pytest.raises(AccountError):
        accounts.issue_reset(accounts.users()[0].id)  # the owner uses Account instead
    owner_id = accounts.users()[0].id
    problem(client.post(f"/api/admin/users/{owner_id}/password-resets"), 400, "invalid_request")


# --- who may open what -----------------------------------------------------------------------


def test_admin_routes_are_the_owners_and_every_other_route_needs_a_session(app, client,
                                                                          accounts):
    signed_out = browser(app)
    for path in ("/api/lessons", "/api/jobs/1", "/api/tasks/1", "/api/openapi.json",
                 "/api/admin/users", "/api/account", "/api/how-it-works", "/api/meta",
                 "/api/jobs/1/exports/json", "/api/no-such-path"):
        body = problem(signed_out.get(path), 401, "not_signed_in")
        assert body["detail"] == SIGN_IN_FIRST and body["instance"] == path, path
    problem(signed_out.post("/api/jobs", json={"lesson_id": "plants"}), 401, "not_signed_in")
    problem(signed_out.delete("/api/lessons/plants"), 401, "not_signed_in")

    owner = sign_in_owner(client)
    tester = browser(app, make_tester(client, "reader"))
    for path in ("/api/admin/users", "/api/admin/invites", "/api/admin/password-resets",
                 "/api/admin/limits"):
        assert problem(tester.get(path), 403, "owner_only")["detail"] == OWNER_ONLY, path
    for method, path, body in (("post", "/api/admin/invites", {}),
                               ("patch", f"/api/admin/users/{owner.id}", {"disabled": True}),
                               ("delete", "/api/admin/invites/1", None),
                               ("post", f"/api/admin/users/{owner.id}/password-resets", None),
                               ("delete", f"/api/admin/users/{owner.id}/lock", None)):
        reply = getattr(tester, method)(path, **({} if body is None else {"json": body}))
        problem(reply, 403, "owner_only")
    assert len(accounts.invites()) == 1 and accounts.user(owner.id).active
    me = tester.get("/api/account").json()
    assert me["user"]["role"] == "tester" and me["privacy_note"] == PRIVACY_NOTE
    assert client.get("/api/account").json()["privacy_note"] is None  # the owner's own
    assert client.get("/api/admin/users").status_code == 200
    with pytest.raises(AccountError):
        accounts.set_disabled(owner.id, True)  # the owner can't be turned off
    problem(client.patch(f"/api/admin/users/{owner.id}", json={"disabled": True}), 400,
            "invalid_request")
    problem(client.patch("/api/admin/users/999", json={"disabled": True}), 404, "not_found")
    problem(client.patch(f"/api/admin/users/{owner.id}", json={}), 400, "invalid_request")


# --- a private space per tester --------------------------------------------------------------


def test_testers_cannot_reach_each_others_lessons_sets_items_or_exports(app, client, store,
                                                                       accounts, tmp_path):
    sign_in_owner(client)
    reader, writer = make_tester(client, "reader"), make_tester(client, "writer")
    a, b = browser(app, reader), browser(app, writer)
    [added] = upload(a, ("plants.json", lesson_json("plants", PLANTS)))
    index_task = added["index_task"]
    job_id = a.post("/api/jobs", json={"mode": "lesson", "lesson_id": "plants",
                                       "n_items": 2}).json()["job_id"]
    run(app)
    [item, *_] = a.get(f"/api/jobs/{job_id}/items").json()["items"]
    item_id = item["item_id"]
    assert a.get(f"/api/jobs/{job_id}/view").status_code == 200
    a.put(f"/api/jobs/{job_id}/share")

    for path in ("/api/lessons/plants", f"/api/jobs/{job_id}", f"/api/jobs/{job_id}/view",
                 f"/api/jobs/{job_id}/inspector", f"/api/jobs/{job_id}/items",
                 f"/api/jobs/{job_id}/result", f"/api/jobs/{job_id}/events",
                 f"/api/jobs/{job_id}/exports/json", f"/api/jobs/{job_id}/exports/csv",
                 f"/api/jobs/{job_id}/exports/docx", f"/api/jobs/{job_id}/reroll",
                 f"/api/jobs/{job_id}/share", f"/api/jobs/{job_id}/practice",
                 f"/api/items/{item_id}", f"/api/tasks/{index_task}"):
        assert problem(b.get(path), 404, "not_found")["code"] == "not_found", path
        assert client.get(path).status_code == 404, path  # nor the owner's space
    for method, path, body in (
            ("delete", f"/api/items/{item_id}", None),
            ("post", f"/api/items/{item_id}/regenerations", None),
            ("post", f"/api/items/{item_id}/restore", None),
            ("post", f"/api/items/{item_id}/revert", None),
            ("put", f"/api/items/{item_id}/keep", None),
            ("patch", f"/api/items/{item_id}", {"stem": "Mine now?"}),
            ("delete", "/api/lessons/plants", None),
            ("post", f"/api/jobs/{job_id}/reroll", None),
            ("delete", f"/api/jobs/{job_id}/share", None)):
        reply = getattr(b, method)(path, **({} if body is None else {"json": body}))
        problem(reply, 404, "not_found")
    assert b.get("/api/lessons").json()["items"] == []
    assert b.get("/api/jobs").json()["items"] == []
    after = a.get(f"/api/jobs/{job_id}/items").json()["items"]
    assert after[0]["stem"] == item["stem"] and not after[0]["deleted"]  # untouched
    assert a.get("/api/lessons/plants").status_code == 200

    # The same ids in B's own space are B's: lesson "plants" (another text), job 1.
    upload(b, ("plants.json", lesson_json("plants", SOIL)))
    b_job = b.post("/api/jobs", json={"mode": "lesson", "lesson_id": "plants",
                                      "n_items": 2}).json()["job_id"]
    assert b_job == job_id
    run(app)
    theirs = b.get(f"/api/jobs/{b_job}/exports/json").json()["items"]
    mine = a.get(f"/api/jobs/{job_id}/exports/json").json()["items"]
    assert all(item["evidence"] in SOIL for item in theirs)
    assert any(item["evidence"] not in PLANTS for item in theirs)
    assert all(item["evidence"] in PLANTS for item in mine)

    # The same PDF from both: two readings, each into its own space.
    pdf = image_pdf(2)
    [mine] = upload(a, ("scan.pdf", pdf, "application/pdf"))
    [theirs] = upload(b, ("scan.pdf", pdf, "application/pdf"))
    assert mine["extract_task"] != theirs["extract_task"]
    problem(b.get(f"/api/tasks/{mine['extract_task']}"), 404, "not_found")
    run(app)
    lesson_a = a.get(f"/api/tasks/{mine['extract_task']}").json()["result"]["lesson_id"]
    lesson_b = b.get(f"/api/tasks/{theirs['extract_task']}").json()["result"]["lesson_id"]
    assert a.get(f"/api/lessons/{lesson_a}").status_code == 200
    assert b.get(f"/api/lessons/{lesson_b}").status_code == 200
    assert store.list_lessons() == []  # nothing of theirs in the owner's library

    folder = tmp_path / "users" / str(reader.id)
    assert (folder / "library.sqlite").is_file() and (folder / MARKER).is_file()
    with Library(folder / "library.sqlite") as on_disk:
        assert on_disk.list_lessons()[0].id == "plants"


def test_a_folder_left_by_another_account_is_moved_aside(app, client, tmp_path):
    sign_in_owner(client)
    stale = tmp_path / "users" / "2"
    stale.mkdir(parents=True)
    (stale / "library.sqlite").write_bytes(b"")  # someone else's, from an older accounts file
    tester = make_tester(client, "reader")
    assert tester.id == 2
    assert browser(app, tester).get("/api/lessons").json()["items"] == []
    assert (stale / MARKER).is_file()
    assert [p.name for p in (tmp_path / "users").iterdir() if p.name.startswith("2.moved-")]


# --- tester limits ---------------------------------------------------------------------------


@pytest.mark.parametrize("limits", [Limits(upload_mb=0.002)])
def test_the_upload_size_limit_and_the_owners_own(app, client):
    sign_in_owner(client)
    tester = browser(app, make_tester(client, "reader"))
    big = ("big.md", ("# Big\n\n" + "Roots absorb water. " * 150).encode(), "text/markdown")
    [skipped] = upload(tester, big)
    assert skipped["status"] == "skipped"
    assert skipped["error"] == "larger than 0.002 MB, the limit per file for testers"
    assert tester.get("/api/lessons").json()["max_upload_mb"] == 0.002  # the drop zone says so
    assert tester.get("/api/auth/session").json()["max_upload_mb"] == 0.002
    assert upload(client, big)[0]["status"] == "added"  # the owner's own limit is far above
    assert client.get("/api/lessons").json()["max_upload_mb"] == 50
    rows = {row["key"]: row for row in client.get("/api/admin/limits").json()["items"]}
    assert rows["upload_mb"]["value"] == 0.002 and rows["upload_mb"]["variable"] == \
        ENV_VARS["upload_mb"]


@pytest.mark.parametrize("limits", [Limits(ocr_pages_per_upload=2, ocr_pages_per_day=4,
                                           ocr_files=1, active_jobs=1, jobs_per_day=2)])
def test_the_ocr_and_question_set_limits_and_the_owner_is_exempt(app, client, accounts, clock):
    owner = sign_in_owner(client)
    reader = make_tester(client, "reader")
    tester = browser(app, reader)
    [over] = upload(tester, ("deck.pdf", image_pdf(3), "application/pdf"))
    assert over["status"] == "skipped" and "needs OCR on 3 pages" in over["error"]
    assert "at most 2 pages read by OCR per file" in over["error"]
    [first] = upload(tester, ("one.pdf", image_pdf(2), "application/pdf"))
    assert first["status"] == "extracting"
    [waits] = upload(tester, ("two.pdf", image_pdf(2), "application/pdf"))
    assert waits["status"] == "skipped" and "would wait behind 1 PDF" in waits["error"]
    run(app)
    assert upload(tester, ("two.pdf", image_pdf(2), "application/pdf"))[0]["status"] == \
        "extracting"
    run(app)
    [none_left] = upload(tester, ("three.pdf", image_pdf(1), "application/pdf"))
    assert none_left["status"] == "skipped"
    assert "only 0 of today's 4 OCR pages are left" in none_left["error"]
    assert "midnight" in none_left["error"]
    owner_pdf = upload(client, ("deck.pdf", image_pdf(3), "application/pdf"))[0]
    assert owner_pdf["status"] == "extracting"  # the owner is exempt

    upload(tester, ("plants.json", lesson_json("plants", PLANTS)))
    job = {"mode": "lesson", "lesson_id": "plants", "n_items": 2}
    assert tester.post("/api/jobs", json=job).status_code == 201
    busy = problem(tester.post("/api/jobs", json=job), 429, "limit_reached")
    assert "1 question set waiting or running" in busy["detail"]
    assert "testers can have 1 at a time" in busy["detail"]
    run(app)
    assert tester.post("/api/jobs", json=job).status_code == 201
    run(app)
    daily = tester.post("/api/jobs", json=job)
    assert "made 2 question sets today" in problem(daily, 429, "limit_reached")["detail"]
    assert daily.headers.get("retry-after", "").isdigit()  # until midnight
    upload(client, ("plants.json", lesson_json("plants", PLANTS)))
    for _ in range(3):
        assert client.post("/api/jobs", json=job).status_code == 201  # the owner: no limit
    users = {u["user"]["id"]: u for u in client.get("/api/admin/users").json()["items"]}
    assert users[reader.id]["jobs_today"] == 2 and users[reader.id]["ocr_today"] == 4
    assert users[owner.id]["status"] == "owner"
    clock.advance(days=1)
    assert tester.post("/api/jobs", json=job).status_code == 201  # a new day


def test_limits_come_from_the_environment():
    assert Limits.from_env({}) == Limits()
    variables = {ENV_VARS["upload_mb"]: "10.5", ENV_VARS["ocr_pages_per_upload"]: "20",
                 ENV_VARS["ocr_pages_per_day"]: "100", ENV_VARS["ocr_files"]: "1",
                 ENV_VARS["active_jobs"]: "1", ENV_VARS["jobs_per_day"]: " 5 "}
    assert Limits.from_env(variables) == Limits(10.5, 20, 100, 1, 1, 5)
    with pytest.raises(ValueError, match="QGEN_TESTER_JOBS_PER_DAY must be a whole number"):
        Limits.from_env({"QGEN_TESTER_JOBS_PER_DAY": "lots"})
    with pytest.raises(ValueError, match="QGEN_TESTER_UPLOAD_MB must be more than 0"):
        Limits.from_env({"QGEN_TESTER_UPLOAD_MB": "0"})


# --- the session state, cookies, headers -----------------------------------------------------


def test_the_session_state_says_who_is_signed_in_and_the_rules(app, client, accounts):
    signed_out = client.get("/api/auth/session").json()
    assert signed_out["signed_in"] is False and signed_out["user"] is None
    assert signed_out["setup_pending"] is True and signed_out["max_upload_mb"] is None
    assert "3 to 32" in signed_out["rules"]["username"]
    assert "10" in signed_out["rules"]["password"]
    owner = accounts.create_owner(accounts.setup_code(), "owner", PASSWORD)
    sign_in(client, owner)
    state = client.get("/api/auth/session").json()
    assert state["signed_in"] is True and state["user"]["username"] == "owner"
    assert state["user"]["is_owner"] and state["setup_pending"] is False
    assert state["max_upload_mb"] == 50
    # a session that does not exist is simply signed out, never an error
    stale = browser(app)
    stale.cookies.set(SESSION_COOKIE, "no-such-token")
    assert stale.get("/api/auth/session").json()["signed_in"] is False


def test_the_cookie_is_secure_behind_an_https_proxy(app, client, accounts):
    accounts.create_owner(accounts.setup_code(), "owner", PASSWORD)
    fields = {"username": "owner", "password": PASSWORD}
    tunnel = browser(app).post("/api/auth/session", json=fields,
                               headers={"X-Forwarded-Proto": "https"})
    cookie = tunnel.headers["set-cookie"]
    assert cookie.startswith(f"{SESSION_COOKIE}=")
    for flag in ("HttpOnly", "Path=/", "Secure", f"Max-Age={30 * 24 * 3600}"):
        assert flag in cookie, flag
    assert "samesite=lax" in cookie.lower()
    local = browser(app).post("/api/auth/session", json=fields).headers["set-cookie"]
    assert "HttpOnly" in local and "Secure" not in local
    https = browser(app, base_url="https://testserver").post("/api/auth/session", json=fields)
    assert "Secure" in https.headers["set-cookie"]  # the request's own scheme counts too
    out = browser(app, accounts.users()[0]).delete("/api/auth/session",
                                                   headers={"X-Forwarded-Proto": "https"})
    assert "Secure" in out.headers["set-cookie"] and "HttpOnly" in out.headers["set-cookie"]


def test_every_response_has_the_security_headers(app, client):
    sign_in_owner(client)
    signed_out = browser(app)
    for reply in (client.get("/api/lessons"), client.get("/api/jobs/999"),
                  client.get("/api/no-such-path"), signed_out.get("/api/auth/session"),
                  signed_out.get("/api/jobs"), signed_out.get("/api/health"),
                  client.post("/api/jobs", json={"mode": "lesson"},
                              headers={"Origin": "http://evil.example"}),
                  client.post("/api/jobs", content="x", headers={"Content-Type": "text/plain"}),
                  client.get("/lessons")):
        headers = reply.headers
        assert headers["x-content-type-options"] == "nosniff", reply.url
        assert headers["referrer-policy"] == "same-origin", reply.url
        assert headers["x-frame-options"] == "DENY", reply.url
        assert "frame-ancestors 'none'" in headers["content-security-policy"], reply.url
        assert headers["cache-control"] == "no-store", reply.url
    assert "access-control-allow-origin" not in client.get(
        "/api/lessons", headers={"Origin": "http://evil.example"}).headers  # no CORS, ever


def test_health_lists_model_names_only_to_the_owner(app, client, monkeypatch):
    import qgen_api.health as health

    status = {"backend": "remote", "reachable": True, "round_trip_ms": 12.5,
              "models": [{"name": "private-tune:latest", "digest_match": None}]}
    monkeypatch.setattr(health, "inference_status", lambda *args, **kwargs: dict(status))
    sign_in_owner(client)
    assert client.get("/api/health").json()["inference"] == status
    public = {"backend": "remote", "reachable": True, "round_trip_ms": 12.5}
    assert browser(app).get("/api/health").json()["inference"] == public
    tester = browser(app, make_tester(client, "tess"))
    assert tester.get("/api/health").json()["inference"] == public
    stale = browser(app)
    stale.cookies.set(SESSION_COOKIE, "not-a-session")
    assert stale.get("/api/health").json()["inference"] == public


def test_public_paths_work_signed_out(app, client, accounts):
    signed_out = browser(app)
    health = signed_out.get("/api/health")
    assert health.status_code == 200 and health.json()["status"] == "ok"
    assert health.json()["inference"]["backend"] in ("local", "remote")
    assert signed_out.get("/api/auth/session").status_code == 200
    assert signed_out.get("/api/auth/setup", params={"code": accounts.setup_code()}
                          ).json() == {"valid": True}
    problem(signed_out.get("/api/auth/signup", params={"code": "nope"}), 404, "invalid_link")
    problem(signed_out.get("/api/auth/reset", params={"code": "nope"}), 404, "invalid_link")
    problem(signed_out.get("/api/practice/no-such-link"), 404, "not_found")  # not 401
    for path in ("/", "/login", "/setup", "/p/abc", "/jobs/1"):  # the web app routes itself
        assert signed_out.get(path).status_code == 200, path


# --- the worker across spaces ----------------------------------------------------------------


def test_the_worker_takes_the_spaces_in_turn(app, client, store):
    sign_in_owner(client)
    tester = make_tester(client, "reader")
    worker = app.state.qgen.worker
    theirs = app.state.qgen.spaces.of(tester).library
    store.add_lesson(PLANTS, lesson_id="plants")
    theirs.add_lesson(SOIL, lesson_id="soil")
    mine = [queue_job(store, "plants", 1) for _ in range(3)]
    their_jobs = [queue_job(theirs, "soil", 1)
                  for _ in range(2)]

    def done(library, job_ids):
        return sum(library.get_job(job_id).status == DONE for job_id in job_ids)

    served = []
    for _ in range(5):
        before = done(store, mine)
        assert worker._step()
        served.append("owner" if done(store, mine) > before else "reader")
    # in turn, then whoever is left
    assert served == ["owner", "reader", "owner", "reader", "owner"]
    assert done(theirs, their_jobs) == 2
    assert not worker._step()
    # A task waits for its space's turn too, and runs before that space's own jobs.
    job = queue_job(store, "plants", 1)
    task = worker.view(str(tester.id)).submit("index", "soil")
    assert worker._step() and task.status == "done" and store.get_job(job).status == QUEUED
    assert worker._step() and store.get_job(job).status == DONE


def test_queued_work_in_a_testers_space_resumes_after_a_restart(store, index, fakes, tmp_path):
    app = create_app(store, index=index, clients=fakes, start_worker=False, limits=Limits(),
                     dist=tmp_path)
    with TestClient(app) as client:
        sign_in_owner(client)
        tester = make_tester(client, "reader")
        library = app.state.qgen.spaces.of(tester).library
        library.add_lesson(SOIL, lesson_id="soil")
        queued = queue_job(library, "soil", 2)
        running = queue_job(library, "soil", 2)
        library.claim_job(running)
    second = create_app(store, index=index, clients=fakes, start_worker=False, limits=Limits(),
                        dist=tmp_path)
    with TestClient(second):
        worker = second.state.qgen.worker
        assert worker.serves(str(tester.id))  # opened at startup: it had work waiting
        assert worker.run_pending() == 1
        library = second.state.qgen.spaces.of(tester).library
        assert library.get_job(queued).status == DONE and len(library.items(queued)) == 2
        assert library.get_job(running).status == FAILED
        assert library.get_job(running).error == INTERRUPTED


def test_disabling_a_tester_stops_their_waiting_work(app, client, accounts):
    sign_in_owner(client)
    tester = make_tester(client, "reader")
    them = browser(app, tester)
    upload(them, ("plants.json", lesson_json("plants", PLANTS)))
    job_id = them.post("/api/jobs", json={"mode": "lesson", "lesson_id": "plants",
                                          "n_items": 2}).json()["job_id"]
    [task] = [t for t in app.state.qgen.worker.tasks(space=str(tester.id)) if t.active]
    assert client.patch(f"/api/admin/users/{tester.id}", json={"disabled": True}).status_code \
        == 200
    library = app.state.qgen.spaces.of(tester).library
    assert library.get_job(job_id).status == FAILED
    assert "disabled" in library.get_job(job_id).error
    assert task.status == FAILED and "disabled" in task.error
    assert run(app) == 0
    assert them.get("/api/lessons").status_code == 401
