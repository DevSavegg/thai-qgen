# Accounts and testers

The web app (`qgen serve`) has accounts, so its owner can let a small group of testers use it
over the internet (see [Optional: remote access through ngrok](../../backend/README.md#optional-remote-access-through-ngrok)).
Everything runs on the host machine and its GPU. There is no email: the owner makes invite links and
password reset links and passes them on by hand.

## The model

- **The owner** runs the app. The first account is the owner's, made once with a setup link the
  server prints at startup. The owner's lessons and question sets are the library in
  `--library-dir` itself, so whatever was there before accounts existed stays the owner's. The
  owner has an Admin page and no limits.
- **Testers** sign up with a single-use invite link from the owner. Each tester has a private
  space: a library and a vector index of their own in `<library-dir>/users/<user_id>/`, opened the
  first time they need it. Testers cannot see each other's work, nor the owner's; the owner sees
  their counts on Admin, not their lessons.
- **Isolation by construction.** Each request is turned into a workspace that holds only its own
  user's library, vector index and view of the worker (`backend/qgen_api/access.py`). Routes reach a library
  only through it. Lesson, question set, question and task ids are per space, so another person's
  id is simply not there: pages, the JSON API, exports and the inspector all answer 404.
- **One GPU, shared fairly.** The single background worker serves every space in turn: one piece of
  work (a task, else a question set) from each space that has some, round-robin. A tester's queue
  never holds up someone else's for more than one piece of work. After a restart, the worker
  reopens every space that still has queued question sets and runs them; a set that was running
  when the app stopped is marked failed, as before.

| Where | What |
|---|---|
| `<library-dir>/library.sqlite`, `qdrant/` | the owner's space (unchanged) |
| `<library-dir>/accounts.sqlite` | users, invites, reset codes, sessions, sign-in events and locks, the day's usage |
| `<library-dir>/users/<user_id>/` | a tester's space: `library.sqlite`, `qdrant/`, and `space.json` (whose folder it is) |

A tester's folder records whose it is. If `accounts.sqlite` is ever replaced, a new account can get
an old id; its folder then names another account, so the app moves it aside to
`users/<id>.moved-<time>/` instead of handing it over.

The CLI (`qgen ingest`, `qgen generate --library`, ...) works on the owner's space only.

## The rules

| What | Rule |
|---|---|
| Usernames | 3-32 characters from `a-z`, `0-9`, `.`, `_`, `-`; case-insensitive (stored in lower case) |
| Passwords | 10-128 characters, no composition rules (NIST SP 800-63B). Refused: equal to the username, on a short list of common passwords, or one character repeated or counted (`aaaaaaaaaa`, `0123456789`). Unicode is normalized (NFKC) |
| Password storage | argon2id with argon2-cffi's `PasswordHasher` defaults; at most 2 hashes at once |
| Invite links | single use, 7 days by default (1-30), revocable, optional note |
| Reset links | single use, 24 hours, made by the owner for a tester; using one signs the tester out everywhere |
| Sessions | a random token (`secrets.token_urlsafe(32)`) in the `qgen_session` cookie; only its SHA-256 is stored. 30 days from the last use (sliding). Cookie: HttpOnly, SameSite=Lax, Path=/, Secure over https (`X-Forwarded-Proto: https` from ngrok, or the request's own scheme) |
| Signing out | deletes the session. Changing a password ends the user's other sessions; disabling a user, or a password reset, ends all of theirs |
| Lockout | 5 failed sign-ins within 15 minutes lock that username, or that client, for 15 minutes. The client is the first `X-Forwarded-For` hop when there is one, else the peer address. A success clears a name's count; the owner's Unlock clears the name and the clients it failed from |
| Error messages | a refused sign-in always says "Wrong username or password." (unknown names are checked against a dummy hash, so the timing is the same); an unusable invite, reset or setup link always gets the same page |
| Practice links | `/p/<token>` opens one finished set as a practice page, with no account (`backend/qgen_api/practice.py`). The set's owner makes it on the set page; the token is `secrets.token_urlsafe(24)` (only its SHA-256 is looked up; the token is kept while it works, for Copy link), one per set at a time, revocable (then 404), and dead while the owner's account is disabled. The request gets no workspace: `AppState.shared_set` finds the one set the token opens, and the page shows only its questions, answers, rationales and source sentences (no lesson text, checks, inspector or other sets). Rate limit: 30 requests per client per 10 minutes, in memory (429 after). The answers are in the page, so it suits practice, not tests |
| Access | every page and API route needs a signed-in user except `/login`, `/signup`, `/setup`, `/reset`, `/static/*` and the practice links `/p/*`. Signed out, pages redirect to `/login?next=<page>` (`next` must be a path on this site) and the API answers 401; Admin is the owner's (403 for testers) |

Every response also carries `X-Content-Type-Options: nosniff`, `Referrer-Policy: same-origin`
(links with codes never leak to other sites) and `X-Frame-Options: DENY` with CSP
`frame-ancestors 'none'`. Pages and the API are sent with `Cache-Control: no-store`. Form posts
from another site are refused, as before (the Origin and Sec-Fetch-Site check).

## Tester limits

The owner has no limits. Each tester limit is an environment variable, read when the app starts
(a bad value stops it with the variable's name). "A day" starts at midnight on the host's clock.
Admin shows the limits in force and each person's counts for today.

| Limit | Variable | Default |
|---|---|---|
| Upload size, per file | `QGEN_TESTER_UPLOAD_MB` | 25 |
| PDF pages read by OCR, per file | `QGEN_TESTER_OCR_PAGES_PER_UPLOAD` | 60 |
| PDF pages read by OCR, per day | `QGEN_TESTER_OCR_PAGES_PER_DAY` | 300 |
| PDFs waiting for OCR or being read at once | `QGEN_TESTER_OCR_FILES` | 3 |
| Question sets waiting or running | `QGEN_TESTER_ACTIVE_JOBS` | 2 |
| Question sets made per day | `QGEN_TESTER_JOBS_PER_DAY` | 30 |

- The cap on questions per set (50, `backend/qgen_api/presets.py` `MAX_N_ITEMS`, the planner's own limit)
  applies to everyone.
- The owner's own upload limit is `MAX_UPLOAD_MB` in `backend/qgen_api/server.py` (50 MB).
- OCR pages count when the PDF is queued, so a reading that fails still counts.
- A file over a limit is skipped with the reason; a question set over a limit is refused with HTTP
  429 and the reason (the composer shows it).
- Regenerating or re-checking a question is not limited; the worker's turns keep it fair.

Example (PowerShell, before starting the app):

```powershell
$env:QGEN_TESTER_JOBS_PER_DAY = "10"
$env:QGEN_TESTER_UPLOAD_MB = "15"
uv run qgen serve --library-dir data/library --port 8000
```

## The owner's tasks

**First start.** Start the app. While there is no owner, the console prints a one-time setup link:

```
No owner account yet. Open this link once to make it (...): http://127.0.0.1:8000/setup?code=...
```

Open it on the host machine and choose the owner's username and password. You land on Admin. The link
works until the owner exists; a restart prints a new one. There is no "localhost bypass": ngrok
forwards visitors from 127.0.0.1, so the code is the only proof.

**Invite a tester.** Admin, *Invite a tester*: optionally note who it is for, keep 7 days or pick
1-30, press *Create invite link*, then *Copy link* and send it yourself (chat, in person). The
link makes one account. Admin lists every invite as *Not used yet*, *Used by ...*, *Expired* or
*Revoked*; *Revoke* stops an unused one. Open Admin through your ngrok address (or set
`QGEN_PUBLIC_URL=https://<your domain>`) so the copied links point there and not at 127.0.0.1.

**Reset a tester's password.** Admin, *People*, *Reset password* on their line. The reset link
shows at the top (and under *Reset links waiting* until it is used or expires); send it yourself.
It works once, for 24 hours. Their old password keeps working until they use the link; using it
signs them out everywhere and lifts any sign-in lock. A newer reset link replaces an older one.

**Other actions.** *Disable* signs a tester out at once, refuses their sign-ins (with the same
generic message) and stops their waiting question sets and PDF readings; a set already running
finishes. *Enable* lets them in again; their space is untouched. *Unlock* lifts a sign-in lock
before its 15 minutes are up. Testers change their own password on *Account* (top bar menu).

**The owner forgot the password.** Stop the app, delete the owner's account, start the app again
and open the new setup link:

```bash
uv run python -c "import sqlite3; c = sqlite3.connect('data/library/accounts.sqlite'); c.execute(\"DELETE FROM users WHERE role = 'owner'\"); c.commit()"
```

The owner's space is the root library, not tied to the account's id, so the new owner account gets
the same lessons and sets. Testers are not affected.

**Backups.** Copy `accounts.sqlite` and `users/` with the library (stop the app first, or copy
the `-wal` files too).

## Not built

- Email of any kind, and self-service password reset.
- Deleting an account (disable it instead; its folder stays in `users/`).
- Limits on regenerations and re-checks, and on the size of a whole upload request (only each
  file is checked).
- The per-client sign-in count trusts the first `X-Forwarded-For` hop. ngrok adds the visitor's
  address, but a visitor can send their own `X-Forwarded-For` first, so the per-client lock can be
  dodged; the per-username lock still caps guessing at 5 tries per 15 minutes per account.
- People behind one shared address (a school network) share one client count: five typos among
  them within 15 minutes lock that address for everyone. The owner's Unlock on any of their names
  lifts it.

## Code and tests

`backend/qgen_api/accounts.py` (the store), `backend/qgen_api/limits.py`, `backend/qgen_api/spaces.py`, `backend/qgen_api/access.py` (workspace,
cookie, `next`), `backend/qgen_api/routes/auth.py`, `backend/qgen_api/routes/account.py` and `backend/qgen_api/routes/admin.py` (the JSON routes), the
`require_user` and `security_headers` middleware in `backend/qgen_api/server.py`, and the worker's spaces in
`backend/qgen_api/worker.py`. Tests run offline with fake models: `backend/tests/test_accounts.py` and
`backend/tests/test_api.py` (signed in as the owner through `backend/tests/signin.py`).
