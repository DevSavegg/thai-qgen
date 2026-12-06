"""
GET /api/meta (the composer's choices, defaults and labels) and GET /api/how-it-works (the
pipeline's stages and where to tune each check). Both are the same for every user.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter

from qgen_api.inspector import how_it_works_json
from qgen_api.views import meta_json

router = APIRouter(tags=["meta"])


@router.get("/api/meta")
def get_meta() -> dict[str, Any]:
    """
    @return the contract's Meta
    """
    return meta_json()


@router.get("/api/how-it-works")
def get_how_it_works() -> dict[str, Any]:
    """
    @return the contract's HowItWorks
    """
    return how_it_works_json()
