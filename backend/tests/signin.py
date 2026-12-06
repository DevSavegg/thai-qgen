"""
Signing a FastAPI TestClient in to the web app, for the app's tests: accounts are made through the
accounts store (as /setup and /signup would make them) and the client gets a real session cookie.
Nothing here is a way around signing in: the app checks the cookie like any other.
"""

from qgen_api.access import SESSION_COOKIE
from qgen_api.accounts import User

OWNER = "owner"
"""The owner's username in the tests."""

PASSWORD = "correct horse battery staple"
"""Every test account's password (long enough, not a common one)."""


def accounts_of(client):
    """
    @param client a TestClient on the app
    @return the app's accounts store
    """
    return client.app.state.qgen.accounts


def sign_in(client, user: User) -> User:
    """
    @param client a TestClient on the app (it keeps the cookie from now on)
    @param user the account to sign in as
    @return the user
    """
    client.cookies.set(SESSION_COOKIE, accounts_of(client).start_session(user.id))
    return user


def sign_in_owner(client) -> User:
    """
    @param client a TestClient on the app, inside its lifespan
    @return the owner, made now if there is none yet, with the client signed in as them
    """
    accounts = accounts_of(client)
    if accounts.has_owner():
        owner = next(user for user in accounts.users() if user.is_owner)
    else:
        owner = accounts.create_owner(accounts.setup_code(), OWNER, PASSWORD)
    return sign_in(client, owner)


def make_tester(client, name: str) -> User:
    """
    @param client a TestClient on the app, inside its lifespan
    @param name the tester's username
    @return a new tester, signed up with a fresh invite (the client is not signed in as them)
    """
    accounts = accounts_of(client)
    return accounts.sign_up(accounts.create_invite().code, name, PASSWORD)
