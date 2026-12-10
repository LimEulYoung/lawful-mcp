"""The research harness's run date for its tests (the one fixture of its ``conftest.py``; ``tests/conftest.py``
does the rest of that file's job)."""

import importlib

import pytest


@pytest.fixture(autouse=True)
def run_date(monkeypatch):
    """Every harness test runs on one date, as an evaluation run does. With no offense_date the tools read the
    version in force today (statutes._today_iso), and the sample holds no version that came into force after it
    was made."""
    statutes = importlib.import_module("lawful_mcp.harness_local.tools.statutes")
    monkeypatch.setattr(statutes, "_today_iso", lambda: "20261104")
