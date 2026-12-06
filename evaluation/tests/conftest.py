"""
Shared set-up for the evaluation tests.

The evaluation tests reuse the in-memory PDF helpers in backend/tests/pdf_fixtures.py
(text_pdf, image_pdf, FakeOcr). That folder is put on sys.path here, so
`uv run pytest evaluation/tests` works on its own as well as inside the whole suite.
"""

import sys
from pathlib import Path

BACKEND_TESTS = Path(__file__).resolve().parents[2] / "backend" / "tests"
"""The folder that holds pdf_fixtures.py."""

if str(BACKEND_TESTS) not in sys.path:
    sys.path.insert(0, str(BACKEND_TESTS))
