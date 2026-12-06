"""
Importable helpers for the web server's tests: fake model clients, sample lessons, request
helpers and readers for the export formats (fixtures.app). The pytest fixtures that use them live
in backend/tests/conftest.py; a conftest module cannot be imported by name once another test
folder (evaluation/tests) has a conftest.py of its own.
"""
