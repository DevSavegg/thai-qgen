"""
The JSON request bodies of the API, as Pydantic models that match docs/api/openapi.yaml's request
schemas. Every model forbids fields the contract does not name (`additionalProperties: false`), so
a misspelt field is a 400 instead of a silently ignored value.

The composer's fields (JobCreate) and an item edit's fields (ItemEdit) are typed loosely on
purpose: qgen_api.presets.parse_job_spec and qgen_api.services.edit_item check them and answer
with the sentences the composer and the edit form show next to the field.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict


class Body(BaseModel):
    """A request body: unknown fields are refused."""

    model_config = ConfigDict(extra="forbid")


class SignIn(Body):
    """
    @param username the account name (any case)
    @param password its password
    """

    username: str
    password: str


class NewAccount(Body):
    """
    The owner's setup or a tester's sign-up.

    @param code the setup or invite code from the link
    @param username the new account's name
    @param password its password
    @param confirm the password again
    """

    code: str
    username: str
    password: str
    confirm: str


class PasswordReset(Body):
    """
    @param code the reset code from the owner's link
    @param password the new password
    @param confirm the new password again
    """

    code: str
    password: str
    confirm: str


class PasswordChange(Body):
    """
    @param current the password now
    @param password the new password
    @param confirm the new password again
    """

    current: str
    password: str
    confirm: str


class UserPatch(Body):
    """
    @param disabled true turns the tester's account off (signs them out, stops their waiting
           work), false turns it on again
    """

    disabled: bool


class InviteCreate(Body):
    """
    @param note who the invite is for, or None
    @param days how long the link works (1 to qgen_api.accounts.MAX_INVITE_DAYS)
    """

    note: str | None = None
    days: int | None = None


class SampleRequest(Body):
    """
    @param lang which sample lesson to add
    """

    lang: Literal["th", "en"]


class JobCreate(Body):
    """
    The composer's choices (qgen_api.presets.parse_job_spec checks each and says what is wrong).
    """

    mode: Any
    lesson_id: Any = None
    topic: Any = None
    lesson_ids: Any = None
    n_items: Any = None
    preset: Any = None
    verifier: Any = None
    seed: Any = None
    repair_rounds: Any = None
    qtype: Any = None
    mix_single: Any = None
    mix_multi: Any = None
    mix_true_false: Any = None
    types: Any = None
    n_options: Any = None
    forms: Any = None
    avoid_repeats: Any = None
    question_style: Any = None
    n_scenarios: Any = None
    per_scenario: Any = None
    scenario_source: Any = None
    question_lang: Any = None

    def values(self) -> dict[str, Any]:
        """
        @return the fields the request gave, for parse_job_spec
        """
        return {name: value for name, value in self.model_dump(exclude_unset=True).items()
                if value is not None}


class RerollStart(Body):
    """
    @param items only these item ids, or None for every failing item a reroll may rewrite
    """

    items: list[int] | None = None


class ItemEdit(Body):
    """
    An edit of a question; fields left out keep their stored value (qgen_api.services.edit_item
    checks the result).
    """

    stem: Any = None
    options: Any = None
    answer_index: Any = None
    answer_indices: Any = None
    is_true: Any = None
    rationale: Any = None

    def given(self) -> dict[str, Any]:
        """
        @return the fields the request gave
        """
        return self.model_dump(exclude_unset=True)


class ScenarioEdit(Body):
    """
    @param title the scenario's new title
    @param text its new text (paragraphs separated by blank lines)
    """

    title: str
    text: str


REQUEST_MODELS: dict[str, type[Body]] = {
    "SignIn": SignIn, "NewAccount": NewAccount, "PasswordReset": PasswordReset,
    "PasswordChange": PasswordChange, "UserPatch": UserPatch, "InviteCreate": InviteCreate,
    "SampleRequest": SampleRequest, "JobCreate": JobCreate, "RerollStart": RerollStart,
    "ItemEdit": ItemEdit, "ScenarioEdit": ScenarioEdit,
}
"""The contract's request schema name -> its model (the contract test checks both forbid extras)."""
