"""The public wiring around the copied harness: settings, tool registration and the MCP argument layer.

The harness tools themselves are covered by ``tests/harness`` (the research harness's own tests). These
tests pin what this repository adds: which settings reach the harness, which tools a client sees and
with what description, and how arguments arrive through the MCP layer.
"""
from __future__ import annotations

import ast
import importlib
import inspect
import json
import os
import sys
from pathlib import Path

import anyio
import pytest

from lawful_mcp import config
from lawful_mcp.harness_local.agents import TOOLS

HARNESS = {f.__name__: f for f in TOOLS}
HARNESS_DIR = Path(config.__file__).resolve().parent / "harness_local"
SETTINGS = ("CORPUS_DB", "HARNESS_DB", "DIVE_API_KEY", "DIVE_BASE_URL", "DIVE_MODEL", "DIVE_TIMEOUT",
            "JEV_API_KEY", "OPENROUTER_API_KEY")


@pytest.fixture
def fresh_server(monkeypatch):
    """Import ``lawful_mcp.server`` anew under the given environment; everything is restored afterwards."""
    dive = importlib.import_module("lawful_mcp.harness_local.tools.precedent_dive")
    monkeypatch.setattr(dive, "DIVE_TIMEOUT_S", dive.DIVE_TIMEOUT_S)
    corpus = os.environ["HARNESS_DB"]
    for name in SETTINGS:  # setenv first, so teardown restores the original state even if absent
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    monkeypatch.setenv("HARNESS_DB", corpus)

    def load(**env):
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        sys.modules.pop("lawful_mcp.server", None)
        return importlib.import_module("lawful_mcp.server")

    yield load
    sys.modules.pop("lawful_mcp.server", None)


def _tools(server):
    return {t.name: t for t in anyio.run(server.mcp.list_tools)}


def _schema(tool):
    return tool.model_dump(by_alias=True, exclude_none=True)["inputSchema"]


def _types(prop):
    branches = prop.get("anyOf", [prop])
    return {b["type"] for b in branches if "type" in b}


# ---------- settings ----------

def test_corpus_db_wins_over_the_harness_name_and_defaults_to_the_sample(monkeypatch):
    monkeypatch.delenv("CORPUS_DB", raising=False)
    monkeypatch.delenv("HARNESS_DB", raising=False)
    assert config.corpus_db_path() == config.DEFAULT_CORPUS_DB
    monkeypatch.setenv("HARNESS_DB", "/h.db")
    assert str(config.corpus_db_path()) == "/h.db"
    monkeypatch.setenv("CORPUS_DB", "/c.db")
    config.export_corpus_path()
    assert os.environ["HARNESS_DB"] == "/c.db"


def test_the_jev_key_is_the_only_switch_for_issue_reordering(fresh_server):
    fresh_server(OPENROUTER_API_KEY="exported-for-something-else")
    assert os.environ["OPENROUTER_API_KEY"] == ""
    fresh_server(JEV_API_KEY="jev-key")
    assert os.environ["OPENROUTER_API_KEY"] == "jev-key"


def test_issue_without_a_key_is_the_plain_search_under_a_note():
    """Fail-open: with no key the reordering step is skipped; the response is the search without an issue, under
    a note that the order is the query's."""
    search = HARNESS["precedent_search"]

    class Ctx:
        deps = None

    plain = search(Ctx(), query="음주운전 무면허운전")
    assert plain.startswith("## status: ok")
    note = "- note: issue 로 순서를 정하지 못했습니다 — 아래는 query 의 낱말로만 정한 순서입니다\n"
    asked = search(Ctx(), query="음주운전 무면허운전", issue="음주운전과 무면허운전은 실체적 경합인가")
    assert note in asked and asked.replace(note, "") == plain


def test_dive_timeout_reaches_the_harness(fresh_server):
    dive = importlib.import_module("lawful_mcp.harness_local.tools.precedent_dive")
    fresh_server(DIVE_TIMEOUT="42")
    assert dive.DIVE_TIMEOUT_S == 42.0
    fresh_server(DIVE_TIMEOUT="soon")
    assert dive.DIVE_TIMEOUT_S == config.DEFAULT_DIVE_TIMEOUT_S


# ---------- registration ----------

def test_without_a_dive_model_every_tool_but_the_dive_is_registered(fresh_server):
    assert sorted(_tools(fresh_server())) == ["precedent_search", "sentencing_read", "sentencing_search",
                                              "statute_read", "statute_search"]


def test_with_a_dive_model_every_harness_tool_is_registered(fresh_server):
    server = fresh_server(DIVE_API_KEY="k", DIVE_BASE_URL="https://example.test/v1", DIVE_MODEL="m")
    assert sorted(_tools(server)) == sorted(HARNESS)


def test_descriptions_are_the_harness_docstrings_and_every_hint_is_explicit(fresh_server):
    server = fresh_server(DIVE_API_KEY="k", DIVE_BASE_URL="https://example.test/v1", DIVE_MODEL="m")
    for name, tool in _tools(server).items():
        assert tool.description == inspect.getdoc(HARNESS[name]), name
        hints = tool.annotations
        assert hints.read_only_hint is True and hints.destructive_hint is False, name
        assert hints.idempotent_hint is not None and hints.open_world_hint is not None, name


def _accepted(schema):
    """What an argument schema accepts: descriptions, titles and defaults left out."""
    if isinstance(schema, dict):
        return {k: _accepted(v) for k, v in schema.items() if k not in ("description", "title", "default")}
    if isinstance(schema, list):
        return [_accepted(v) for v in schema]
    return schema


def test_wrapper_arguments_are_the_harness_arguments(fresh_server):
    """Same names, same required set and the same accepted types as the harness tool. A wrapper narrower than the
    harness sends a call the harness would take back with a validation error before the tool sees it."""
    from pydantic_ai.tools import Tool

    server = fresh_server(DIVE_API_KEY="k", DIVE_BASE_URL="https://example.test/v1", DIVE_MODEL="m")
    for name, tool in _tools(server).items():
        params = [p for p in inspect.signature(HARNESS[name]).parameters if p != "ctx"]
        ours, theirs = _schema(tool), Tool(HARNESS[name]).function_schema.json_schema
        assert list(ours["properties"]) == params, name
        assert ours.get("required", []) == theirs.get("required", []), name
        for param in params:
            assert _accepted(ours["properties"][param]) == _accepted(theirs["properties"][param]), f"{name}.{param}"


def test_model_facing_text_names_no_tool_this_server_lacks():
    """The server registers no web tools; a response pointing the model at one sends it looking for a call it
    cannot make. Every string literal is checked (descriptions, messages, prompts); comments, which reach no
    model, may name the API's web tools."""
    for path in HARNESS_DIR.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                assert "web_fetch" not in node.value and "web_search" not in node.value, f"{path}:{node.lineno}"


# ---------- the MCP argument layer ----------

def test_charge_ids_is_a_required_list_and_the_other_strings_stay_narrow(fresh_server):
    tools = _tools(fresh_server())
    schema = _schema(tools["sentencing_read"])
    assert _types(schema["properties"]["charge_ids"]) == {"array"}
    assert schema["required"] == ["charge_ids", "offense_date"]   # the date is given or null, never left out
    for tool, field in (("precedent_search", "query"), ("precedent_search", "issue"),
                        ("precedent_search", "case_number"), ("precedent_search", "court_name"),
                        ("statute_search", "query"), ("sentencing_search", "query"),
                        ("sentencing_read", "offense_date")):
        assert "array" not in _types(_schema(tools[tool])["properties"][field]), f"{tool}.{field}"


def test_charge_ids_arrive_as_a_list_however_the_client_sends_them(fresh_server):
    """The SDK json-decodes a string argument unless its annotation is exactly ``str`` (``pre_parse_json``),
    and the harness's validator folds a bare string into a one-id list."""
    from lawful_mcp.harness_local.tools.sentencing_search import charge_id

    server = fresh_server()
    ids = [charge_id("사기"), charge_id("폭행")]

    def text(charge_ids):
        return str(anyio.run(server.mcp.call_tool, "sentencing_read", {"charge_ids": charge_ids, "offense_date": None}))

    as_list = text(ids)
    assert "## status: ok" in as_list
    assert text(json.dumps(ids, ensure_ascii=False)) == as_list
    assert text(ids[0]) == text([ids[0]])


def test_articles_reach_the_harness_in_every_form_it_takes(fresh_server, monkeypatch):
    """A single string ('제347조의2', '185,188'), a number or a list goes through as given; a list sent as a JSON
    string arrives decoded (SDK ``pre_parse_json``). Folding each into a list is the harness's job."""
    server = fresh_server()
    passed = []
    monkeypatch.setitem(server._T, "statute_read",
                        lambda ctx, **kw: passed.append(kw["articles"]) or "## status: ok")
    for articles in ("제347조의2", "185,188", 347, [347, "348"], '["393", "750"]', ["750"]):
        anyio.run(server.mcp.call_tool, "statute_read", {"statute_id": 34292, "articles": articles})
    assert passed == ["제347조의2", "185,188", 347, [347, "348"], ["393", "750"], ["750"]]


def test_a_list_given_for_a_search_query_is_refused_not_searched(fresh_server):
    """Joining it would quietly run a search for '음주운전, 무면허' — there is no answer prepared for a list."""
    from mcp.server.mcpserver.exceptions import ToolError

    server = fresh_server()
    with pytest.raises(ToolError, match="valid string"):
        anyio.run(server.mcp.call_tool, "precedent_search", {"query": ["음주운전", "무면허"]})


# ---------- unknown arguments ----------

# One call per tool with defined arguments only; the bodies are stubs, so the values mean nothing.
_VALID_CALLS = {
    "precedent_search": {"query": "임대차 보증금", "court_level": "대법원"},
    "statute_search": {"query": "저작권법"},
    "statute_read": {"statute_id": 23949, "articles": "제7조"},
    "sentencing_search": {"query": "사기"},
    "sentencing_read": {"charge_ids": ["사기#0000"], "offense_date": "2024.1.1"},
    "precedent_dive": {"case_id": 60717, "question": "쟁점"},
}


def _stubbed_server(fresh_server, monkeypatch):
    """A server with every tool registered and every tool body replaced; returns (server, calls the bodies got)."""
    server = fresh_server(DIVE_API_KEY="k", DIVE_BASE_URL="https://example.test/v1", DIVE_MODEL="m")
    called = []

    def body(name):
        def sync(ctx, **kw):
            called.append((name, kw))
            return f"## status: ok\n- from: {name}"

        async def asynchronous(ctx, **kw):
            return sync(ctx, **kw)
        return asynchronous if name == "precedent_dive" else sync

    for name in list(server._T):
        monkeypatch.setitem(server._T, name, body(name))
    monkeypatch.setattr(server, "_ctx", lambda: None)
    return server, called


def test_an_unknown_argument_gets_a_notice_instead_of_a_lookup(fresh_server, monkeypatch):
    """The SDK drops an argument a tool does not define, so a misnamed one (`article` for `articles`) would get the
    reply to a different lookup with status: ok. The names in the notice come from the tool's inputSchema."""
    server, called = _stubbed_server(fresh_server, monkeypatch)
    tools = anyio.run(server.mcp.list_tools)
    assert {t.name for t in tools} == set(_VALID_CALLS), "add a valid call for the new tool"
    for tool in tools:
        allowed = list(_schema(tool)["properties"])
        result = anyio.run(server.mcp.call_tool, tool.name, {**_VALID_CALLS[tool.name], "no_such_arg": 1})
        text = result.content[0].text
        assert text == ("## status: unknown_argument\n"
                        f"- message: 'no_such_arg' 은 없는 인자입니다. 쓸 수 있는 인자: {', '.join(allowed)}"), tool.name
        # A plain result shaped like the other error replies, so a client validating `result` takes it as is.
        assert not result.is_error and result.structured_content == {"result": text}, tool.name
    assert called == [], "a call with an unknown argument reached a tool"


def test_the_notice_names_every_unknown_argument_on_one_bounded_line(fresh_server, monkeypatch):
    server, called = _stubbed_server(fresh_server, monkeypatch)
    text = anyio.run(server.mcp.call_tool, "statute_read", {"law": "저작권법", "article": "7"}).content[0].text
    assert text == ("## status: unknown_argument\n"
                    "- message: 'law', 'article' 은 없는 인자입니다. 쓸 수 있는 인자: statute_id, articles, offense_date")
    many = {"줄\n바꿈" + "가" * 500: 1} | {f"x{i}": 1 for i in range(30)}
    text = anyio.run(server.mcp.call_tool, "statute_read", many).content[0].text
    assert text.count("\n") == 1 and len(text) < 600 and "'줄 바꿈가" in text and "외 21개" in text
    assert called == []


def test_a_call_with_defined_arguments_only_reaches_the_tool_unchanged(fresh_server, monkeypatch):
    server, called = _stubbed_server(fresh_server, monkeypatch)
    for name, arguments in _VALID_CALLS.items():
        result = anyio.run(server.mcp.call_tool, name, dict(arguments))
        assert result.content[0].text == f"## status: ok\n- from: {name}" and not result.is_error
        got_name, got = called[-1]
        assert got_name == name and {k: v for k, v in got.items() if v is not None} == arguments
    # A call with no arguments goes to the tool too, which says missing_input itself.
    anyio.run(server.mcp.call_tool, "statute_read", {})
    assert called[-1] == ("statute_read", {"statute_id": None, "articles": None, "offense_date": None})


def test_current_protocol_revision_is_served_not_rejected(fresh_server):
    """Modern clients (e.g. claude.ai) send protocol revision 2026-07-28 with _meta."""
    import httpx
    from mcp_types import (
        CLIENT_CAPABILITIES_META_KEY,
        CLIENT_INFO_META_KEY,
        PROTOCOL_VERSION_META_KEY,
    )
    from mcp_types.version import SUPPORTED_PROTOCOL_VERSIONS

    modern = "2026-07-28"
    assert modern in SUPPORTED_PROTOCOL_VERSIONS, f"SDK does not support {modern}"
    meta = {
        PROTOCOL_VERSION_META_KEY: modern,
        CLIENT_CAPABILITIES_META_KEY: {},
        CLIENT_INFO_META_KEY: {"name": "test-client", "version": "1"},
    }
    server = fresh_server()

    async def run():
        app = server._streamable_app()
        async with server.mcp.session_manager.run():
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
                r = await client.post(
                    "/mcp",
                    headers={
                        "Accept": "application/json",
                        "Content-Type": "application/json",
                        "MCP-Protocol-Version": modern,
                        "mcp-method": "tools/list",
                    },
                    json={"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {"_meta": meta}},
                )
                assert r.status_code == 200, f"{modern} rejected: {r.text[:200]}"
                tools = r.json()["result"]["tools"]
                assert "precedent_search" in {t["name"] for t in tools}
                assert "readOnlyHint" in tools[0]["annotations"]

    anyio.run(run)
