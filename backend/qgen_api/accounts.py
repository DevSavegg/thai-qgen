"""
The web app's accounts: who may sign in, the invite codes that let a tester sign up, the password
reset codes, the sessions that keep a browser signed in, the failed sign-ins that lock a name or a
client for a while, and the work each person queued today (for the tester limits, qgen_api.limits).
One SQLite file next to the library: <library-dir>/accounts.sqlite.

Tables:

| table        | one row per                 | main columns                                         |
|--------------|-----------------------------|------------------------------------------------------|
| users        | person who can sign in      | username (lower case, unique), password_hash         |
|              |                             | (argon2id), role owner / tester, created_at,         |
|              |                             | last_seen_at, disabled_at, invite_id                 |
| invites      | invite code the owner made  | code_hash (SHA-256), code (kept while it can be      |
|              |                             | used, for Copy link), note, created_at, expires_at,  |
|              |                             | used_at, used_by, revoked_at                         |
| resets       | password reset code         | user_id, code_hash, code (while usable), created_at, |
|              |                             | expires_at, used_at, revoked_at                      |
| sessions     | signed-in browser           | token_hash (SHA-256 of the cookie's token), user_id, |
|              |                             | created_at, seen_at, expires_at                      |
| login_events | sign-in attempt, or unlock  | username tried, user_id, client, outcome ok / fail / |
|              |                             | locked / unlock, created_at                          |
| login_locks  | locked name or client       | scope user / client, key, locked_until               |
| usage        | counted piece of work       | user_id, kind job / ocr_pages, amount, ref (what was |
|              |                             | counted, so nothing counts twice), created_at        |
| shares       | practice link to a set      | token_hash (SHA-256), token (kept while it works,    |
|              |                             | for Copy link), user_id (whose space), job_id,       |
|              |                             | created_at, revoked_at                               |
| meta         | setting                     | schema_version                                       |

The rules (docs/design/accounts.md):

- Usernames: 3-32 characters from a-z, 0-9, ".", "_" and "-", stored in lower case, so they are
  case-insensitive. Passwords: 10-128 characters after Unicode NFKC normalization, with no
  composition rules (NIST SP 800-63B); one equal to the username, on COMMON_PASSWORDS, or one
  character repeated or counted up or down ("aaaaaaaaaa", "0123456789") is refused. Passwords are
  hashed with argon2-cffi's PasswordHasher defaults (argon2id); at most HASH_SLOTS hashes run at
  once, so a burst of sign-ins can't take all the memory.
- The first account is the owner's, made at /setup with a one-time code the server logs at
  startup (setup_code). Every later account is a tester's, made at /signup with an invite code:
  single-use, INVITE_DAYS days by default, revocable. Every code is random (secrets) and looked up
  by its SHA-256.
- A session token is secrets.token_urlsafe(32); only its SHA-256 is stored. A session lasts
  SESSION_DAYS days from its last use (sliding; the expiry moves at most once per
  SESSION_REFRESH_S). Signing out deletes the session; changing a password deletes the user's
  other sessions; disabling a user, or a password reset, deletes all of theirs.
- Sign-in: MAX_FAILURES failures within FAILURE_WINDOW_S for one username, or from one client,
  lock that name or client for LOCK_S. Sign-ins run one at a time, so a burst can't slip extra
  tries past the count. The refusal never says why (WRONG_LOGIN): unknown names are
  checked against a dummy hash and counted and locked like real ones, so neither the answer nor
  its timing tells whether a name exists. A success clears a name's count; only the owner's
  Unlock (or time) clears a client's.
- A practice link (/p/<token>, qgen_api.practice) is secrets.token_urlsafe(SHARE_TOKEN_BYTES), looked
  up by its SHA-256; one per set at a time, revocable by the set's owner, and dead while its
  owner's account is disabled.

Threads: one connection, shared behind a lock (a request makes a few short reads and at most a
couple of writes), in WAL mode. The connection opens on first use, so close() can be followed by
more use (an app started twice in one process, as the tests do).

Tuning knobs: SESSION_DAYS, SESSION_REFRESH_S, INVITE_DAYS, MAX_INVITE_DAYS, RESET_HOURS,
MAX_FAILURES, FAILURE_WINDOW_S, LOCK_S, HASH_SLOTS, EVENT_KEEP_DAYS, COMMON_PASSWORDS.
"""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
import sqlite3
import threading
import unicodedata
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError

SCHEMA_VERSION = 1
"""Version of the tables below; a file with another version is refused rather than misread."""

OWNER, TESTER = "owner", "tester"
"""The two roles: the owner runs the app (the root library, the admin page); testers are invited."""

MIN_USERNAME, MAX_USERNAME = 3, 32
"""Username length, in characters."""

MIN_PASSWORD, MAX_PASSWORD = 10, 128
"""Password length, in characters after NFKC normalization (NIST SP 800-63B asks at least 8)."""

SESSION_DAYS = 30
"""A session ends this many days after its last use."""

SESSION_REFRESH_S = 60
"""
A session's expiry (and its user's last seen time) moves at most this often, so a page polling
every few seconds writes once a minute, not on every request; the cookie is sent again then too.
"""

INVITE_DAYS = 7
"""An invite code works this many days unless the owner picks another number."""

MAX_INVITE_DAYS = 30
"""The longest an invite may last."""

RESET_HOURS = 24
"""A password reset code works this many hours."""

MAX_FAILURES = 5
"""Failed sign-ins within FAILURE_WINDOW_S that lock a username, or a client, for LOCK_S."""

FAILURE_WINDOW_S = 15 * 60
"""The window MAX_FAILURES is counted in."""

LOCK_S = 15 * 60
"""How long a lock lasts."""

HASH_SLOTS = 2
"""
Password hashes (or checks) running at once. Each takes about 64 MB and 40 ms with argon2-cffi's
defaults; more sign-ins than this wait their turn.
"""

EVENT_KEEP_DAYS = 30
"""Sign-in events older than this are deleted (they only matter for FAILURE_WINDOW_S)."""

WRONG_LOGIN = "Wrong username or password."
"""The one message a refused sign-in gets, whatever the reason."""

USERNAME_RULE = "3 to 32 characters: letters a-z, digits, dot, dash or underscore."
"""The username rule, as the forms state it."""

PASSWORD_RULE = "At least 10 characters. A few unrelated words make a good one."
"""The password rule, as the forms state it."""

COMMON_PASSWORDS = frozenset("""
0000000000 0123456789 0987654321 1111111111 1122334455 1212121212 1231231231 123123123123
1234512345 1234554321 1234567890 12345678900 12345678910 123456789a 123456789q 1234567890a
1234567890q 1234qwerty 1q2w3e4r5t 1q2w3e4r5t6y 1qaz2wsx3edc 1qazxsw23edc 2222222222
5555555555 7777777777 8888888888 9876543210 9999999999 a123456789 a1b2c3d4e5 aa12345678
abc1234567 abcd123456 abcdef1234 admin12345 admin123456 administrator administrator1
asdfasdfasdf asdfghjkl1 asdfghjkl123 baseball123 basketball basketball1 batman1234 changeme123
chocolate1 computer123 dragon1234 football12 football123 iloveyou12 iloveyou123 iloveyou1234
jennifer123 letmein123 letmein1234 liverpool1 loveyou1234 manchester master1234 michael123
monkey1234 p@ssw0rd123 p@ssword123 passw0rd123 password!1 password-123 password1! password12
password123 password123! password1234 princess123 q1w2e3r4t5 q123456789 qazwsxedc123
qwerty1234 qwerty12345 qwerty123456 qwertyuiop qwertyuiop1 qwertyuiop123 rootroot12
starwars123 sunshine123 superman123 test123456 testtest12 thai-qgen123 thaiqgen123 trustno1234
welcome123 welcome1234 whatever123 zaq12wsxcde3 zxcvbnm123 zxcvbnm1234 0812345678 0912345678
""".split())
"""
Passwords refused as too common: well-known ones of 10 or more characters (shorter ones fail the
length rule anyway), compared in lower case.
"""

_USERNAME = re.compile(r"[A-Za-z0-9._-]{%d,%d}" % (MIN_USERNAME, MAX_USERNAME), re.ASCII)

_HASH_SLOTS = threading.BoundedSemaphore(HASH_SLOTS)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('owner', 'tester')),
    created_at TEXT NOT NULL,
    last_seen_at TEXT,
    disabled_at TEXT,
    invite_id INTEGER REFERENCES invites(id)
);
CREATE UNIQUE INDEX IF NOT EXISTS one_owner ON users (role) WHERE role = 'owner';
CREATE TABLE IF NOT EXISTS invites (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    code_hash TEXT NOT NULL UNIQUE,
    code TEXT,
    note TEXT,
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    used_at TEXT,
    used_by INTEGER REFERENCES users(id),
    revoked_at TEXT
);
CREATE TABLE IF NOT EXISTS resets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    code_hash TEXT NOT NULL UNIQUE,
    code TEXT,
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    used_at TEXT,
    revoked_at TEXT
);
CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    token_hash TEXT NOT NULL UNIQUE,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    created_at TEXT NOT NULL,
    seen_at TEXT NOT NULL,
    expires_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS sessions_by_user ON sessions (user_id);
CREATE TABLE IF NOT EXISTS login_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT NOT NULL,
    user_id INTEGER,
    client TEXT NOT NULL,
    outcome TEXT NOT NULL CHECK (outcome IN ('ok', 'fail', 'locked', 'unlock')),
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS login_events_by_name ON login_events (username, created_at);
CREATE INDEX IF NOT EXISTS login_events_by_client ON login_events (client, created_at);
CREATE TABLE IF NOT EXISTS login_locks (
    scope TEXT NOT NULL CHECK (scope IN ('user', 'client')),
    key TEXT NOT NULL,
    locked_until TEXT NOT NULL,
    PRIMARY KEY (scope, key)
);
CREATE TABLE IF NOT EXISTS usage (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    kind TEXT NOT NULL CHECK (kind IN ('job', 'ocr_pages')),
    amount INTEGER NOT NULL,
    ref TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE (user_id, kind, ref)
);
CREATE INDEX IF NOT EXISTS usage_by_day ON usage (user_id, kind, created_at);
CREATE TABLE IF NOT EXISTS shares (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    token_hash TEXT NOT NULL UNIQUE,
    token TEXT,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    job_id INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    revoked_at TEXT
);
CREATE INDEX IF NOT EXISTS shares_by_set ON shares (user_id, job_id);
"""

SHARE_TOKEN_BYTES = 24
"""Random bytes in a practice link's token (32 URL-safe characters; secrets.token_urlsafe)."""

JOB, OCR_PAGES = "job", "ocr_pages"
"""What a usage row counts: a question set made, or PDF pages queued for OCR."""


class AccountError(ValueError):
    """Something a form asked for can't be done; the message says what to change."""


class LoginRefused(Exception):
    """A sign-in was refused; the reason is never told (WRONG_LOGIN)."""

    def __init__(self) -> None:
        super().__init__(WRONG_LOGIN)


@dataclass(frozen=True)
class User:
    """
    A person who can sign in.

    @param id the user id (also the name of the tester's folder, <library-dir>/users/<id>/)
    @param username the name, in lower case
    @param role "owner" or "tester"
    @param created_at when the account was made (ISO 8601, UTC)
    @param last_seen_at when a request last moved the session's expiry, or None
    @param disabled_at when the owner turned the account off, or None
    """

    id: int
    username: str
    role: str
    created_at: str
    last_seen_at: str | None
    disabled_at: str | None

    @property
    def is_owner(self) -> bool:
        """
        @return true for the owner
        """
        return self.role == OWNER

    @property
    def active(self) -> bool:
        """
        @return true unless the owner turned the account off
        """
        return self.disabled_at is None


@dataclass(frozen=True)
class Invite:
    """
    An invite code and what became of it.

    @param id the invite id
    @param code the code while it can be used (for Copy link), else None
    @param note the owner's note on who it is for, or None
    @param created_at when it was made
    @param expires_at when it stops working
    @param used_at when someone signed up with it, or None
    @param used_by the name of the account made with it, or None
    @param revoked_at when the owner revoked it, or None
    """

    id: int
    code: str | None
    note: str | None
    created_at: str
    expires_at: str
    used_at: str | None
    used_by: str | None
    revoked_at: str | None

    def status(self, now: str) -> str:
        """
        @param now the current time as stamp() writes it
        @return "unused", "used", "expired" or "revoked"
        """
        if self.revoked_at:
            return "revoked"
        if self.used_at:
            return "used"
        return "expired" if self.expires_at <= now else "unused"


@dataclass(frozen=True)
class Reset:
    """
    A password reset code the owner made for a tester.

    @param id the reset id
    @param user_id whose password it resets
    @param code the code while it can be used, else None
    @param created_at when it was made
    @param expires_at when it stops working
    """

    id: int
    user_id: int
    code: str | None
    created_at: str
    expires_at: str


@dataclass(frozen=True)
class SignedIn:
    """
    A valid session.

    @param user whose it is
    @param session_id the session row
    @param refreshed true if this request moved its expiry (send the cookie again)
    """

    user: User
    session_id: int
    refreshed: bool


def stamp(moment: datetime) -> str:
    """
    @param moment an aware datetime
    @return it in UTC, ISO 8601 with milliseconds (as the library writes times), so stamps sort
            as text
    """
    return moment.astimezone(timezone.utc).isoformat(timespec="milliseconds")


def day_start(moment: datetime) -> datetime:
    """
    @param moment an aware datetime
    @return the last midnight before it on this computer's clock (the tester limits count "a
            day" from there)
    """
    local = moment.astimezone()
    return local.replace(hour=0, minute=0, second=0, microsecond=0)


def digest(code: str) -> str:
    """
    @param code a token or code
    @return its SHA-256, the only form the file keeps for lookups
    """
    return hashlib.sha256(code.encode("utf-8")).hexdigest()


def check_username(name: str) -> str:
    """
    @param name a username as typed
    @return it without surrounding spaces, in lower case
    @throws AccountError if it breaks USERNAME_RULE
    """
    raw = str(name or "").strip()
    if not _USERNAME.fullmatch(raw):
        raise AccountError(f"Choose a username of {USERNAME_RULE[0].lower()}{USERNAME_RULE[1:]}")
    return raw.lower()


def normalize_password(password: str) -> str:
    """
    @param password a password as typed
    @return it in Unicode NFKC, so the same characters typed on another keyboard match
    """
    return unicodedata.normalize("NFKC", str(password or ""))


def check_password(password: str, username: str) -> str:
    """
    @param password a new password as typed
    @param username the account's username
    @return the password, normalized (normalize_password)
    @throws AccountError if it is too short or too long, equals the username, is on
            COMMON_PASSWORDS, or is one character repeated or a run like "abcdefghij"
    """
    value = normalize_password(password)
    if len(value) < MIN_PASSWORD:
        raise AccountError(f"Use a password of at least {MIN_PASSWORD} characters.")
    if len(value) > MAX_PASSWORD:
        raise AccountError(f"Use a password of at most {MAX_PASSWORD} characters.")
    folded = value.casefold()
    if folded == str(username or "").casefold():
        raise AccountError("Your password can't be your username.")
    if folded in COMMON_PASSWORDS or _is_run(folded):
        raise AccountError("That password is too easy to guess. A few unrelated words make a "
                           "good one.")
    return value


def _is_run(text: str) -> bool:
    """
    @param text a password
    @return true if it is one character repeated, or characters counting up or down by one
            ("aaaaaaaaaa", "0123456789", "zyxwvutsrq")
    """
    steps = {ord(b) - ord(a) for a, b in zip(text, text[1:])}
    return len(steps) == 1 and steps <= {-1, 0, 1}


class Accounts:
    """
    The accounts file (module docstring). Safe to share between threads.

    @param path the SQLite file; made (with its folder) if missing
    @param hasher the password hasher, or None for argon2-cffi's PasswordHasher defaults
    @throws ValueError if the file holds tables of another SCHEMA_VERSION
    """

    def __init__(self, path: str | Path, *, hasher: PasswordHasher | None = None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.now: Callable[[], datetime] = lambda: datetime.now(timezone.utc)
        """The clock (tests move it)."""
        self._hasher = hasher or PasswordHasher()
        self._lock = threading.RLock()
        self._login_lock = threading.Lock()  # sign-ins run one at a time (log_in)
        self._db: sqlite3.Connection | None = None
        self._dummy: str | None = None
        self._setup_code: str | None = None
        with self._write() as conn:
            row = conn.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()
            if row is None:
                conn.execute("INSERT INTO meta VALUES ('schema_version', ?)",
                             (str(SCHEMA_VERSION),))
            elif row["value"] != str(SCHEMA_VERSION):
                raise ValueError(f"{self.path} has accounts schema version {row['value']}, this "
                                 f"code reads version {SCHEMA_VERSION}")

    # --- the connection -----------------------------------------------------------------------

    def _conn(self) -> sqlite3.Connection:
        """
        @return the connection, opened (with the tables) on first use; call with the lock held
        """
        if self._db is None:
            conn = sqlite3.connect(self.path, timeout=30.0, isolation_level=None,
                                   check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("PRAGMA synchronous = NORMAL")
            conn.executescript(_SCHEMA)
            self._db = conn
        return self._db

    @contextmanager
    def _write(self) -> Iterator[sqlite3.Connection]:
        """
        Runs a block as one write transaction, holding the lock.

        @return (as a context manager) the connection inside the transaction
        """
        with self._lock:
            conn = self._conn()
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
            except BaseException:
                conn.execute("ROLLBACK")
                raise
            conn.execute("COMMIT")

    def _read(self, sql: str, params: tuple = ()) -> list[sqlite3.Row]:
        """
        @param sql a query
        @param params its parameters
        @return its rows
        """
        with self._lock:
            return self._conn().execute(sql, params).fetchall()

    def close(self) -> None:
        """Closes the connection; the next use opens it again."""
        with self._lock:
            if self._db is not None:
                self._db.close()
                self._db = None

    def _stamp(self, later: timedelta = timedelta()) -> str:
        """
        @param later how far after now
        @return that time as stamp() writes it
        """
        return stamp(self.now() + later)

    # --- passwords ----------------------------------------------------------------------------

    def _hash(self, password: str) -> str:
        """
        @param password a checked, normalized password
        @return its argon2id hash
        """
        with _HASH_SLOTS:
            return self._hasher.hash(password)

    def _verify(self, password_hash: str, password: str) -> bool:
        """
        @param password_hash a stored hash (call with a hash slot held)
        @param password a password as typed, normalized
        @return whether they match
        """
        try:
            return self._hasher.verify(password_hash, password)
        except (VerifyMismatchError, VerificationError, InvalidHashError):
            return False

    def _dummy_hash(self) -> str:
        """
        @return a hash no password matches, checked for unknown names so they take as long
        """
        if self._dummy is None:
            self._dummy = self._hasher.hash(secrets.token_urlsafe(24))
        return self._dummy

    # --- users --------------------------------------------------------------------------------

    @staticmethod
    def _user(row: sqlite3.Row) -> User:
        """
        @param row a users row
        @return the User
        """
        return User(id=row["id"], username=row["username"], role=row["role"],
                    created_at=row["created_at"], last_seen_at=row["last_seen_at"],
                    disabled_at=row["disabled_at"])

    def users(self) -> list[User]:
        """
        @return everyone, the owner first, then oldest first
        """
        rows = self._read("SELECT * FROM users ORDER BY role = 'owner' DESC, id")
        return [self._user(row) for row in rows]

    def user(self, user_id: int) -> User | None:
        """
        @param user_id a user id
        @return that user, or None
        """
        rows = self._read("SELECT * FROM users WHERE id = ?", (user_id,))
        return self._user(rows[0]) if rows else None

    def has_owner(self) -> bool:
        """
        @return true once the owner's account exists
        """
        return bool(self._read("SELECT 1 FROM users WHERE role = 'owner'"))

    def _insert_user(self, conn: sqlite3.Connection, username: str, password_hash: str,
                     role: str, invite_id: int | None = None) -> int:
        """
        @param conn the connection inside a write transaction
        @param username a checked username
        @param password_hash its password's hash
        @param role "owner" or "tester"
        @param invite_id the invite it was made with, or None
        @return the new user's id
        @throws AccountError if the username is taken
        """
        if conn.execute("SELECT 1 FROM users WHERE username = ?", (username,)).fetchone():
            raise AccountError("That username is taken. Choose another.")
        cursor = conn.execute(
            "INSERT INTO users (username, password_hash, role, created_at, invite_id) "
            "VALUES (?, ?, ?, ?, ?)", (username, password_hash, role, self._stamp(), invite_id))
        return cursor.lastrowid

    # --- the owner ----------------------------------------------------------------------------

    def setup_code(self) -> str | None:
        """
        @return the one-time code /setup asks for while there is no owner (made on first call,
                kept in memory, so a restart makes a new one), or None once the owner exists
        """
        with self._lock:
            if self.has_owner():
                self._setup_code = None
                return None
            if self._setup_code is None:
                self._setup_code = secrets.token_urlsafe(32)
            return self._setup_code

    def setup_code_ok(self, code: str | None) -> bool:
        """
        @param code a code from the setup link
        @return true while there is no owner and it is the setup code
        """
        expected = self.setup_code()
        return (expected is not None and code is not None
                and hmac.compare_digest(digest(code), digest(expected)))

    def create_owner(self, code: str | None, username: str, password: str) -> User:
        """
        @param code the setup code
        @param username the owner's username
        @param password the owner's password
        @return the owner
        @throws LookupError if the code is wrong or the owner exists
        @throws AccountError if the username or password breaks a rule
        """
        if not self.setup_code_ok(code):
            raise LookupError("no such setup link")
        name = check_username(username)
        password_hash = self._hash(check_password(password, name))
        try:
            with self._write() as conn:
                user_id = self._insert_user(conn, name, password_hash, OWNER)
        except sqlite3.IntegrityError as e:  # another request made the owner meanwhile
            raise LookupError("no such setup link") from e
        with self._lock:
            self._setup_code = None
        return self.user(user_id)

    # --- invites ------------------------------------------------------------------------------

    @staticmethod
    def _invite(row: sqlite3.Row) -> Invite:
        """
        @param row an invites row joined with the user's name as used_by_name
        @return the Invite
        """
        return Invite(id=row["id"], code=row["code"], note=row["note"],
                      created_at=row["created_at"], expires_at=row["expires_at"],
                      used_at=row["used_at"], used_by=row["used_by_name"],
                      revoked_at=row["revoked_at"])

    def create_invite(self, *, note: str | None = None, days: int = INVITE_DAYS) -> Invite:
        """
        @param note who it is for, or None
        @param days how many days it works, 1 to MAX_INVITE_DAYS
        @return the new invite, with its code
        @throws AccountError if days is out of range or the note is too long
        """
        if not 1 <= days <= MAX_INVITE_DAYS:
            raise AccountError(f"An invite can last 1 to {MAX_INVITE_DAYS} days.")
        note = (note or "").strip() or None
        if note is not None and len(note) > 200:
            raise AccountError("Keep the note under 200 characters.")
        code = secrets.token_urlsafe(16)
        with self._write() as conn:
            cursor = conn.execute(
                "INSERT INTO invites (code_hash, code, note, created_at, expires_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (digest(code), code, note, self._stamp(), self._stamp(timedelta(days=days))))
        return self.invite(cursor.lastrowid)

    def invite(self, invite_id: int) -> Invite | None:
        """
        @param invite_id an invite id
        @return that invite, or None
        """
        rows = self._read("SELECT i.*, u.username AS used_by_name FROM invites i "
                          "LEFT JOIN users u ON u.id = i.used_by WHERE i.id = ?", (invite_id,))
        return self._invite(rows[0]) if rows else None

    def invites(self) -> list[Invite]:
        """
        @return every invite, newest first; the code of an expired one is forgotten here
        """
        with self._write() as conn:
            conn.execute("UPDATE invites SET code = NULL WHERE code IS NOT NULL AND "
                         "expires_at <= ?", (self._stamp(),))
        rows = self._read("SELECT i.*, u.username AS used_by_name FROM invites i "
                          "LEFT JOIN users u ON u.id = i.used_by ORDER BY i.id DESC")
        return [self._invite(row) for row in rows]

    def revoke_invite(self, invite_id: int) -> bool:
        """
        @param invite_id an invite
        @return true if it was still unused and is now revoked
        """
        with self._write() as conn:
            changed = conn.execute(
                "UPDATE invites SET revoked_at = ?, code = NULL WHERE id = ? AND used_at IS NULL "
                "AND revoked_at IS NULL", (self._stamp(), invite_id)).rowcount
        return bool(changed)

    def _usable_invite(self, conn: sqlite3.Connection, code: str | None) -> sqlite3.Row | None:
        """
        @param conn the connection (with the lock held)
        @param code an invite code
        @return its row if it can be used now, else None
        """
        if not code:
            return None
        row = conn.execute("SELECT * FROM invites WHERE code_hash = ?", (digest(code),)).fetchone()
        if (row is None or row["used_at"] or row["revoked_at"]
                or row["expires_at"] <= self._stamp()):
            return None
        return row

    def invite_ok(self, code: str | None) -> bool:
        """
        @param code a code from an invite link
        @return true if someone can sign up with it now
        """
        with self._lock:
            return self._usable_invite(self._conn(), code) is not None

    def sign_up(self, code: str | None, username: str, password: str) -> User:
        """
        Makes a tester's account with an invite code, which is then used up.

        @param code the invite code
        @param username the new username
        @param password the new password
        @return the new tester
        @throws LookupError if the code is unknown, used, revoked or expired
        @throws AccountError if the username is taken or breaks a rule, or the password does
        """
        if not self.invite_ok(code):
            raise LookupError("no such invite")
        name = check_username(username)
        password_hash = self._hash(check_password(password, name))
        with self._write() as conn:
            invite = self._usable_invite(conn, code)
            if invite is None:  # used up while the password was hashed
                raise LookupError("no such invite")
            user_id = self._insert_user(conn, name, password_hash, TESTER, invite["id"])
            conn.execute("UPDATE invites SET used_at = ?, used_by = ?, code = NULL WHERE id = ?",
                         (self._stamp(), user_id, invite["id"]))
        return self.user(user_id)

    # --- sign-in and its throttle -------------------------------------------------------------

    def log_in(self, username: str, password: str, client: str) -> tuple[User, str]:
        """
        Checks a sign-in, recording it and locking a name or client that fails too often, and
        starts the session it earns.

        Sign-ins run one at a time, so the lock check, the password check and the record of the
        outcome can't interleave (two at once could otherwise both pass the check before either
        failure counts). The session is stored only if the password is still the one just
        checked: a password change or reset made meanwhile wins over a sign-in with the old one.

        @param username the name as typed
        @param password the password as typed
        @param client who is asking (the first X-Forwarded-For hop, else the peer address)
        @return the user and the new session's token, if the name and password match an active
                account that is not locked
        @throws LoginRefused otherwise, always with the same message
        """
        name = str(username or "").strip().lower()[:2 * MAX_USERNAME]
        client = str(client or "unknown")[:64]
        # Longer than any stored password can be, so cutting it never makes a wrong one match.
        secret = normalize_password(password)[:MAX_PASSWORD + 1]
        with self._login_lock, _HASH_SLOTS:
            locked = self._locked(name, client)
            rows = self._read("SELECT * FROM users WHERE username = ?", (name,)) if name else []
            row = rows[0] if rows else None
            stored = row["password_hash"] if row is not None else self._dummy_hash()
            matches = self._verify(stored, secret) and row is not None
            if locked:
                self._record(name, row, client, "locked")
                raise LoginRefused()
            if not matches or row["disabled_at"] is not None:
                self._fail(name, row, client)
                raise LoginRefused()
            rehashed = (self._hasher.hash(secret) if self._hasher.check_needs_rehash(stored)
                        else None)
            with self._write() as conn:
                now = conn.execute("SELECT password_hash, disabled_at FROM users WHERE id = ?",
                                   (row["id"],)).fetchone()
                if now is None or now["password_hash"] != stored or now["disabled_at"]:
                    raise LoginRefused()  # changed, reset or disabled while it was checked
                if rehashed is not None:
                    conn.execute("UPDATE users SET password_hash = ? WHERE id = ?",
                                 (rehashed, row["id"]))
                token = self._insert_session(conn, row["id"])
            self._record(name, row, client, "ok")
        return self._user(row), token

    def _locked(self, name: str, client: str) -> str | None:
        """
        @param name a username tried
        @param client a client
        @return until when either is locked, or None
        """
        rows = self._read(
            "SELECT max(locked_until) AS until FROM login_locks WHERE locked_until > ? AND "
            "((scope = 'user' AND key = ?) OR (scope = 'client' AND key = ?))",
            (self._stamp(), name, client))
        return rows[0]["until"] if rows else None

    def _record(self, name: str, row: sqlite3.Row | None, client: str, outcome: str) -> None:
        """
        @param name the username tried
        @param row its users row, or None
        @param client the client
        @param outcome "ok", "fail", "locked" or "unlock"
        """
        with self._write() as conn:
            conn.execute("INSERT INTO login_events (username, user_id, client, outcome, "
                         "created_at) VALUES (?, ?, ?, ?, ?)",
                         (name, None if row is None else row["id"], client, outcome,
                          self._stamp()))
            if outcome == "ok":
                conn.execute("DELETE FROM login_events WHERE created_at < ?",
                             (self._stamp(-timedelta(days=EVENT_KEEP_DAYS)),))

    def _fail(self, name: str, row: sqlite3.Row | None, client: str) -> None:
        """
        Records a failed sign-in and locks the name or the client if it reached MAX_FAILURES.

        @param name the username tried ("" counts for the client only)
        @param row its users row, or None
        @param client the client
        """
        self._record(name, row, client, "fail")
        since = self._stamp(-timedelta(seconds=FAILURE_WINDOW_S))
        until = self._stamp(timedelta(seconds=LOCK_S))
        with self._write() as conn:
            # "Since the last success or unlock" goes by event id: two events can share a stamp.
            if name:
                failures = conn.execute(
                    "SELECT count(*) FROM login_events WHERE username = ? AND outcome = 'fail' "
                    "AND created_at > ? AND id > coalesce((SELECT max(id) FROM login_events "
                    "WHERE username = ? AND outcome IN ('ok', 'unlock')), 0)",
                    (name, since, name)).fetchone()[0]
                if failures >= MAX_FAILURES:
                    self._lock_key(conn, "user", name, until)
            failures = conn.execute(
                "SELECT count(*) FROM login_events WHERE client = ? AND outcome = 'fail' AND "
                "created_at > ? AND id > coalesce((SELECT max(id) FROM login_events "
                "WHERE client = ? AND outcome = 'unlock'), 0)",
                (client, since, client)).fetchone()[0]
            if failures >= MAX_FAILURES:
                self._lock_key(conn, "client", client, until)

    @staticmethod
    def _lock_key(conn: sqlite3.Connection, scope: str, key: str, until: str) -> None:
        """
        @param conn the connection inside a write transaction
        @param scope "user" or "client"
        @param key the username or the client
        @param until when the lock ends
        """
        conn.execute("INSERT INTO login_locks VALUES (?, ?, ?) ON CONFLICT (scope, key) DO "
                     "UPDATE SET locked_until = excluded.locked_until", (scope, key, until))

    def locked_until(self, username: str) -> str | None:
        """
        @param username a username
        @return until when sign-ins with it are locked, or None
        """
        rows = self._read("SELECT locked_until FROM login_locks WHERE scope = 'user' AND key = ? "
                          "AND locked_until > ?", (username, self._stamp()))
        return rows[0]["locked_until"] if rows else None

    def unlock(self, user_id: int) -> bool:
        """
        Lifts the lock on a user's name, and on every client that failed with that name lately,
        and starts their failure counts again.

        @param user_id the user
        @return true if the user exists
        """
        user = self.user(user_id)
        if user is None:
            return False
        since = self._stamp(-timedelta(seconds=FAILURE_WINDOW_S + LOCK_S))
        now = self._stamp()
        with self._write() as conn:
            clients = [row["client"] for row in conn.execute(
                "SELECT DISTINCT client FROM login_events WHERE username = ? AND outcome IN "
                "('fail', 'locked') AND created_at > ?", (user.username, since))]
            conn.execute("DELETE FROM login_locks WHERE scope = 'user' AND key = ?",
                         (user.username,))
            conn.execute("INSERT INTO login_events (username, user_id, client, outcome, "
                         "created_at) VALUES (?, ?, '', 'unlock', ?)",
                         (user.username, user.id, now))
            for client in clients:
                conn.execute("DELETE FROM login_locks WHERE scope = 'client' AND key = ?",
                             (client,))
                conn.execute("INSERT INTO login_events (username, user_id, client, outcome, "
                             "created_at) VALUES ('', NULL, ?, 'unlock', ?)", (client, now))
        return True

    # --- sessions -----------------------------------------------------------------------------

    def start_session(self, user_id: int) -> str:
        """
        Starts a session for a user who just proved who they are some other way (setup, sign-up,
        a reset link); a sign-in gets its session from log_in.

        @param user_id the user
        @return the new session's token, for the cookie (only its SHA-256 is stored)
        """
        with self._write() as conn:
            return self._insert_session(conn, user_id)

    def _insert_session(self, conn: sqlite3.Connection, user_id: int) -> str:
        """
        @param conn the connection inside a write transaction
        @param user_id the user
        @return the new session's token (expired sessions are cleared on the way)
        """
        token = secrets.token_urlsafe(32)
        now = self._stamp()
        conn.execute("DELETE FROM sessions WHERE expires_at <= ?", (now,))
        conn.execute("INSERT INTO sessions (token_hash, user_id, created_at, seen_at, "
                     "expires_at) VALUES (?, ?, ?, ?, ?)",
                     (digest(token), user_id, now, now,
                      self._stamp(timedelta(days=SESSION_DAYS))))
        conn.execute("UPDATE users SET last_seen_at = ? WHERE id = ?", (now, user_id))
        return token

    def session(self, token: str | None) -> SignedIn | None:
        """
        Looks a cookie's session up, moving its expiry when SESSION_REFRESH_S has passed.

        @param token the cookie's token, or None
        @return the signed-in user, or None if the token is unknown, expired or its user is off
        """
        if not token or len(token) > 128:
            return None
        rows = self._read("SELECT s.id AS session_id, s.seen_at, s.expires_at AS ends, u.* "
                          "FROM sessions s JOIN users u ON u.id = s.user_id "
                          "WHERE s.token_hash = ?", (digest(token),))
        if not rows:
            return None
        row = rows[0]
        now = self.now()
        if row["ends"] <= stamp(now) or row["disabled_at"] is not None:
            with self._write() as conn:
                conn.execute("DELETE FROM sessions WHERE id = ?", (row["session_id"],))
            return None
        refreshed = (now - datetime.fromisoformat(row["seen_at"])).total_seconds() >= \
            SESSION_REFRESH_S
        if refreshed:
            with self._write() as conn:
                conn.execute("UPDATE sessions SET seen_at = ?, expires_at = ? WHERE id = ?",
                             (stamp(now), stamp(now + timedelta(days=SESSION_DAYS)),
                              row["session_id"]))
                conn.execute("UPDATE users SET last_seen_at = ? WHERE id = ?",
                             (stamp(now), row["id"]))
        return SignedIn(self._user(row), row["session_id"], refreshed)

    def end_session(self, token: str | None) -> None:
        """
        @param token a cookie's token (signing out); unknown tokens are ignored
        """
        if token:
            with self._write() as conn:
                conn.execute("DELETE FROM sessions WHERE token_hash = ?", (digest(token),))

    def end_sessions(self, user_id: int, *, keep: int | None = None) -> int:
        """
        @param user_id a user
        @param keep a session of theirs to leave, or None for none
        @return how many sessions ended
        """
        with self._write() as conn:
            return conn.execute("DELETE FROM sessions WHERE user_id = ? AND id IS NOT ?",
                                (user_id, keep)).rowcount

    def session_count(self, user_id: int) -> int:
        """
        @param user_id a user
        @return how many sessions they have that have not expired
        """
        rows = self._read("SELECT count(*) AS n FROM sessions WHERE user_id = ? AND "
                          "expires_at > ?", (user_id, self._stamp()))
        return rows[0]["n"]

    # --- passwords: change and reset ----------------------------------------------------------

    def change_password(self, user_id: int, current: str, new: str, *,
                        keep_session: int | None) -> None:
        """
        @param user_id the signed-in user
        @param current their password now
        @param new the new password
        @param keep_session the session to keep (the one changing it); every other one ends
        @throws AccountError if the current password is wrong or the new one breaks a rule
        """
        user = self.user(user_id)
        rows = self._read("SELECT password_hash FROM users WHERE id = ?", (user_id,))
        if user is None or not rows:
            raise AccountError("There is no such account.")
        with _HASH_SLOTS:
            ok = self._verify(rows[0]["password_hash"],
                              normalize_password(current)[:MAX_PASSWORD + 1])
        if not ok:
            raise AccountError("Your current password is not right.")
        password_hash = self._hash(check_password(new, user.username))
        with self._write() as conn:
            conn.execute("UPDATE users SET password_hash = ? WHERE id = ?",
                         (password_hash, user_id))
        self.end_sessions(user_id, keep=keep_session)

    def issue_reset(self, user_id: int) -> Reset:
        """
        Makes a one-time code that sets a new password for a tester; earlier ones stop working.

        @param user_id the tester
        @return the reset, with its code
        @throws AccountError if the user is unknown or the owner (who changes it on Account)
        """
        user = self.user(user_id)
        if user is None or user.is_owner:
            raise AccountError("Only a tester's password can be reset here.")
        code = secrets.token_urlsafe(16)
        now, expires = self._stamp(), self._stamp(timedelta(hours=RESET_HOURS))
        with self._write() as conn:
            conn.execute("UPDATE resets SET revoked_at = ?, code = NULL WHERE user_id = ? AND "
                         "used_at IS NULL AND revoked_at IS NULL", (now, user_id))
            cursor = conn.execute(
                "INSERT INTO resets (user_id, code_hash, code, created_at, expires_at) "
                "VALUES (?, ?, ?, ?, ?)", (user_id, digest(code), code, now, expires))
        return Reset(cursor.lastrowid, user_id, code, now, expires)

    def pending_resets(self) -> dict[int, Reset]:
        """
        @return user id -> the reset code they can still use
        """
        rows = self._read("SELECT * FROM resets WHERE used_at IS NULL AND revoked_at IS NULL "
                          "AND code IS NOT NULL AND expires_at > ?", (self._stamp(),))
        return {row["user_id"]: Reset(row["id"], row["user_id"], row["code"], row["created_at"],
                                      row["expires_at"]) for row in rows}

    def _usable_reset(self, conn: sqlite3.Connection, code: str | None) -> sqlite3.Row | None:
        """
        @param conn the connection (with the lock held)
        @param code a reset code
        @return its row joined with its user's, if it can be used now, else None
        """
        if not code:
            return None
        row = conn.execute("SELECT r.*, u.username, u.disabled_at FROM resets r JOIN users u ON "
                           "u.id = r.user_id WHERE r.code_hash = ?", (digest(code),)).fetchone()
        if (row is None or row["used_at"] or row["revoked_at"] or row["disabled_at"]
                or row["expires_at"] <= self._stamp()):
            return None
        return row

    def reset_user(self, code: str | None) -> User | None:
        """
        @param code a code from a reset link
        @return whose password it resets, if it can be used now, else None
        """
        with self._lock:
            row = self._usable_reset(self._conn(), code)
        return None if row is None else self.user(row["user_id"])

    def use_reset(self, code: str | None, password: str) -> User:
        """
        Sets a new password with a reset code, which is then used up; every session of the user
        ends and their sign-in lock lifts.

        @param code the reset code
        @param password the new password
        @return the user
        @throws LookupError if the code is unknown, used, revoked or expired
        @throws AccountError if the password breaks a rule
        """
        user = self.reset_user(code)
        if user is None:
            raise LookupError("no such reset")
        password_hash = self._hash(check_password(password, user.username))
        with self._write() as conn:
            row = self._usable_reset(conn, code)
            if row is None:
                raise LookupError("no such reset")
            conn.execute("UPDATE users SET password_hash = ? WHERE id = ?",
                         (password_hash, user.id))
            conn.execute("UPDATE resets SET used_at = ?, code = NULL WHERE id = ?",
                         (self._stamp(), row["id"]))
        self.end_sessions(user.id)
        self.unlock(user.id)
        return user

    # --- the owner's controls -----------------------------------------------------------------

    def set_disabled(self, user_id: int, disabled: bool) -> User:
        """
        Turns a tester's account off (every session ends) or on again.

        @param user_id the tester
        @param disabled true to turn it off
        @return the user now
        @throws AccountError if the user is unknown or the owner
        """
        user = self.user(user_id)
        if user is None or user.is_owner:
            raise AccountError("Only a tester's account can be turned off.")
        with self._write() as conn:
            conn.execute("UPDATE users SET disabled_at = ? WHERE id = ?",
                         (self._stamp() if disabled else None, user_id))
            if disabled:
                conn.execute("DELETE FROM sessions WHERE user_id = ?", (user_id,))
        return self.user(user_id)

    # --- usage --------------------------------------------------------------------------------

    def record_usage(self, user_id: int, kind: str, amount: int, ref: str) -> bool:
        """
        @param user_id whose work it is
        @param kind "job" or "ocr_pages"
        @param amount how much (1 per job; pages for OCR)
        @param ref what it was, e.g. "job 12" (the same ref is never counted twice)
        @return true if it was counted now
        """
        with self._write() as conn:
            return bool(conn.execute(
                "INSERT OR IGNORE INTO usage (user_id, kind, amount, ref, created_at) "
                "VALUES (?, ?, ?, ?, ?)", (user_id, kind, amount, ref, self._stamp())).rowcount)

    def usage_today(self, user_id: int, kind: str) -> int:
        """
        @param user_id a user
        @param kind "job" or "ocr_pages"
        @return how much they used since midnight (this computer's clock)
        """
        rows = self._read("SELECT coalesce(sum(amount), 0) AS n FROM usage WHERE user_id = ? AND "
                          "kind = ? AND created_at >= ?",
                          (user_id, kind, stamp(day_start(self.now()))))
        return rows[0]["n"]

    # --- practice links -----------------------------------------------------------------------

    def share_token(self, user_id: int, job_id: int) -> str | None:
        """
        @param user_id whose space the set is in
        @param job_id the set
        @return its working practice link's token, or None if it has none
        """
        rows = self._read("SELECT token FROM shares WHERE user_id = ? AND job_id = ? AND "
                          "revoked_at IS NULL ORDER BY id DESC LIMIT 1", (user_id, job_id))
        return rows[0]["token"] if rows else None

    def create_share(self, user_id: int, job_id: int) -> str:
        """
        @param user_id whose space the set is in
        @param job_id the set
        @return the set's practice link token: the working one if there is one, else a new one
        """
        token = secrets.token_urlsafe(SHARE_TOKEN_BYTES)
        with self._write() as conn:
            row = conn.execute("SELECT token FROM shares WHERE user_id = ? AND job_id = ? AND "
                               "revoked_at IS NULL", (user_id, job_id)).fetchone()
            if row is not None:
                return row["token"]
            conn.execute("INSERT INTO shares (token_hash, token, user_id, job_id, created_at) "
                         "VALUES (?, ?, ?, ?, ?)",
                         (digest(token), token, user_id, job_id, self._stamp()))
        return token

    def revoke_share(self, user_id: int, job_id: int) -> bool:
        """
        @param user_id whose space the set is in
        @param job_id the set
        @return true if a working link was revoked (it answers 404 from now on)
        """
        with self._write() as conn:
            changed = conn.execute(
                "UPDATE shares SET revoked_at = ?, token = NULL WHERE user_id = ? AND job_id = ? "
                "AND revoked_at IS NULL", (self._stamp(), user_id, job_id)).rowcount
        return bool(changed)

    def shared_set(self, token: str | None) -> tuple[User, int] | None:
        """
        @param token a practice link's token, from the URL
        @return whose space and which set it opens, or None if it is unknown, revoked, or its
                owner's account is disabled
        """
        if not token or len(token) > 200:
            return None
        rows = self._read("SELECT u.*, s.job_id AS shared_job FROM shares s JOIN users u ON "
                          "u.id = s.user_id WHERE s.token_hash = ? AND s.revoked_at IS NULL",
                          (digest(token),))
        if not rows:
            return None
        user = self._user(rows[0])
        return (user, rows[0]["shared_job"]) if user.active else None

    def usage_today_by_user(self) -> dict[int, dict[str, int]]:
        """
        @return user id -> kind -> how much since midnight, for everyone who used anything
        """
        rows = self._read("SELECT user_id, kind, sum(amount) AS n FROM usage WHERE "
                          "created_at >= ? GROUP BY user_id, kind",
                          (stamp(day_start(self.now())),))
        usage: dict[int, dict[str, int]] = {}
        for row in rows:
            usage.setdefault(row["user_id"], {})[row["kind"]] = row["n"]
        return usage
