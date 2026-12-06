"""
The /api answers a test session received, for the contract test (test_contract.py): conftest.py
appends each one to API_RESPONSES as a Recorded.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Recorded:
    """
    One answer to an /api request.

    @param method the request's method
    @param path the request's path
    @param status the response's status code
    @param media_type its Content-Type without parameters
    @param headers its headers (lower-case names)
    @param body its body
    """

    method: str
    path: str
    status: int
    media_type: str
    headers: dict[str, str]
    body: bytes


API_RESPONSES: list[Recorded] = []
"""Every /api answer a TestClient received in this session, in order."""
