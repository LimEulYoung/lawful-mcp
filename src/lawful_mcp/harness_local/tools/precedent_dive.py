"""precedent_dive — hand one judgment's text to an isolated sub-agent.

The text is not put into the main LLM context; it goes to a sub-agent as its prompt. The sub-agent
model is injected through `HarnessDeps.dive_subagent`, so it can be swapped.

Only `content_md` is given to the sub-agent — `summary`/`generated_summary` are left out: they largely
duplicate the text, and Supreme Court summaries run to 12.5K characters.
"""
from __future__ import annotations

import asyncio
from typing import Any

from pydantic_ai import RunContext

from ..deps import HarnessDeps, open_db
from ._coerce import coerce_int, coerce_str
from .precedent_search import _statute_line, court_label


# Text truncation — the guard against outliers in the sub-agent's context (texts run to 1.3M characters). A Korean
# judgment puts the disposition (which states the sentence) at the end, so the tail is kept.
# The value follows the corpus, not the model: text length is p99 25K and p99.9 71K characters, so 60K keeps 99.9%
# of the texts whole. Revisit only for a dive model whose context window is below 60K tokens.
DIVE_TEXT_HEAD = 40_000
DIVE_TEXT_TAIL = 20_000
DIVE_THRESHOLD = DIVE_TEXT_HEAD + DIVE_TEXT_TAIL
DIVE_QUESTION_MAX_CHARS = 1_000

# Upper bound on waiting for the summary (seconds). The bound is the tool's: pydantic-ai's default HTTP client
# allows a 600 s read and the OpenAI SDK retries a timeout twice, so one dive could otherwise hang for 30 minutes.
# On timeout the judgment is returned as unread (`status: timeout`). Keep it out of the dive model's settings, so
# there is one bound.
DIVE_TIMEOUT_S = 15


def _clip_question(question: str) -> str:
    """Cap the extraction question's length, `…` included — keeps a runaway prompt from swallowing the
    sub-agent's input."""
    if len(question) <= DIVE_QUESTION_MAX_CHARS:
        return question
    return question[: DIVE_QUESTION_MAX_CHARS - 1].rstrip() + "…"


def _truncate_for_dive(text: str) -> str:
    if len(text) <= DIVE_THRESHOLD:
        return text
    return text[:DIVE_TEXT_HEAD] + "\n\n[...중략...]\n\n" + text[-DIVE_TEXT_TAIL:]


# The two answers without a judgment say what to do next and give no url: the system prompt tells the model to cite a
# judgment by the url a tool gave. The evaluation's block wrapper answers a blocked id through `not_found` too.
_NO_JUDGMENT = {
    "not_found": "이 DB에 이 id 의 판결이 없습니다 — precedent_search 결과의 id 를 넣으세요.",
    "missing_input": "case_id 와 question 이 모두 필요합니다.",
}


def _format_response_md(resp: dict[str, Any]) -> str:
    """precedent_dive response dict → markdown-KV string (null/false fields omitted)."""
    status = resp.get("status", "ok")
    lines: list[str] = [f"## status: {status}"]
    message = resp.get("message") or _NO_JUDGMENT.get(status)
    if message:
        lines.append(f"- message: {message}")

    # case metadata (the id alone when there is no judgment)
    case_id = resp.get("case_id")
    case_no = resp.get("case_number")
    case_name = resp.get("case_name")
    court = resp.get("court")
    if case_id is not None or case_no or case_name:
        lines.append("## case")
        if case_id is not None:
            lines.append(f"- id: {case_id}")
            if status not in _NO_JUDGMENT:
                lines.append(f"- url: https://lawful.crow-tit.com/cases/{case_id}")
        if case_no:
            lines.append(f"- case_no: {case_no}")
        if case_name:
            lines.append(f"- case_name: {case_name}")
        if court:
            lines.append(f"- court: {court}")
        if resp.get("reference_statute"):
            lines.append(f"- statute: {_statute_line(resp['reference_statute'])}")
    # body truncated flag — shown only when the text was cut (lets the LLM judge how reliable the dive is)
    if resp.get("text_truncated"):
        lines.append(f"## 판결문이 길어 일부만 읽음: 앞 {DIVE_TEXT_HEAD}자 + 뒤 {DIVE_TEXT_TAIL}자(가운데 생략)")
    if resp.get("not_in_text"):
        # The sub-agent sets the flag both when the text answers nothing and when it lacks part of what was asked
        # (37 of the 38 flagged results on record carry content below), so the mark claims no more than that.
        lines.append("## 질문한 것 중 판결문에 없는 내용이 있음")
        if resp.get("text_truncated"):
            lines.append("- 읽은 부분에 없다는 뜻이다 — 생략한 가운데 부분에 있을 수 있다.")
    if resp.get("summary"):
        # The result has two strands: judgment lines the sub-agent carried over verbatim as `> ` (holdings,
        # reasoning, citation notation) and a summary of the rest. The text_kind line marks only the `> ` lines as
        # original text, so the summary is not read as quotable. Code does not check the `> ` lines against the
        # judgment; the sub-agent's instructions carry that.
        lines.append("## 판결문 확인 결과")
        lines.append("- text_kind: '> ' 로 시작하는 줄은 판결문 원문, 나머지는 요약")
        lines.append(resp["summary"])

    return "\n".join(lines)


async def precedent_dive(
    ctx: RunContext[HarnessDeps],
    case_id: int,
    question: str,
) -> str:
    """판결문 읽기 — precedent_search 결과의 판결 하나의 판결문을 읽어, question에 답하는 내용을 1,000자
    안팎으로 돌려줍니다.

    Args:
      case_id: precedent_search 결과의 id.
      question: 이 판결에서 확인할 쟁점·항목.
    """
    case_id = coerce_int(case_id)
    question = coerce_str(question)
    if case_id is None or not question:
        return _format_response_md({"status": "missing_input", "case_id": case_id})
    question = _clip_question(question)

    conn = open_db()
    try:
        case = conn.execute(
            """
            SELECT case_number, case_name, court_name, court_level, decision_date,
                   COALESCE(decision_year, case_year) AS year,
                   reference_statute,
                   content_md
            FROM prec_cases WHERE id = ?
            """,
            (case_id,),
        ).fetchone()
    finally:
        conn.close()

    if case is None:
        return _format_response_md({"status": "not_found", "case_id": case_id})
    court = court_label(case["court_name"], case["court_level"], case["decision_date"], case["year"])
    head = {
        "case_id": case_id,
        "case_number": case["case_number"],
        "case_name": case["case_name"],
        "court": court,
        "reference_statute": case["reference_statute"],
    }

    # The sub-agent keeps its own usage, so its requests do not count toward the main model's request limit.
    body = (case["content_md"] or "").strip()
    unread = None
    if not body:    # 214 judgments of the corpus have no text (null): there is nothing to hand to the sub-agent
        unread = ("no_text", "이 DB에 이 판결의 판결문 본문이 없습니다")
    else:
        user_prompt = (
            f"## 질문\n{question}\n\n"
            f"## 판결문 (사건번호: {case['case_number']}, {court or '?'})\n\n"
            f"## 원문\n{_truncate_for_dive(body)}"
        )
        try:
            result = await asyncio.wait_for(ctx.deps.dive_subagent.run(user_prompt), timeout=DIVE_TIMEOUT_S)
        except asyncio.TimeoutError:
            unread = ("timeout", f"{DIVE_TIMEOUT_S:.0f}초 안에 판결문 읽기가 끝나지 않았습니다")
        except Exception:  # noqa: BLE001 — provider errors (429, 5xx, malformed output) fail open like the timeout
            unread = ("error", "판결문 읽기가 실패했습니다")
    if unread:
        # fail-open — the summary did not arrive (or there is no text), so **the tool did not die; the text went
        # unread**. Saying so in both status and message lets the model tell this apart from "read it and found
        # nothing".
        return _format_response_md({
            "status": unread[0],
            **head,
            "message": (f"{unread[1]} — 이 판결문은 읽지 못한 것으로 보고, "
                        "판례 검색의 발췌로 답하거나 다른 판례를 확인하세요."),
        })
    dive = result.output  # DiveResult; its validator caps the summary length

    return _format_response_md({
        "status": "ok",
        **head,
        "summary": dive.summary,
        "not_in_text": dive.not_in_text,
        "text_truncated": len(body) > DIVE_THRESHOLD,
    })
