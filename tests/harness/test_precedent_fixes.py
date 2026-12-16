"""Judgment output and search fixes: full decision dates, the Supreme Court level, the court filter and the excerpt
guidance — on small databases built from the sample database's table definitions."""

import asyncio
import importlib
import sqlite3
from pathlib import Path

from lawful_mcp.harness_local.deps import HarnessDeps

ps = importlib.import_module("lawful_mcp.harness_local.tools.precedent_search")
dive = importlib.import_module("lawful_mcp.harness_local.tools.precedent_dive")
SAMPLE = Path(__file__).resolve().parents[2] / "data/fixture.db"
ROWS = [  # id, case_number, court_name, court_level, decision_date, year, holdings
    (1, "92다3083", "대법원", "대법원", "1993-02-26", 1993, "토지대장에 기재된 소유권이전등록의 추정력"),
    (3, "2018누10258", "부산고등법원", "2심", None, 2018, None),
    (4, "2011다52727", "대법원", "대법원", "2012-02-16", 2012, "구상권자인 공동불법행위자 측에 과실이 없는 경우"),
    (7, "2016고단1667", "수원지방법원", "1심", "2016-09-21", 2016, None),
    (8, "2016고단1667", "수원지방법원 성남지원", "1심", "2016-09-21", 2016, None),
]


def small_db(path):
    """A judgment table with the sample database's definition and the rows above."""
    schema = sqlite3.connect(SAMPLE).execute("SELECT sql FROM sqlite_master WHERE name='prec_cases'").fetchone()[0]
    db = sqlite3.connect(path)
    db.execute(schema)
    db.executemany(
        "INSERT INTO prec_cases (id, source, source_id, case_number, case_name, court_name, court_level, decision_date,"
        " decision_year, holdings, content_md) VALUES (?, 's', ?, ?, '구상금', ?, ?, ?, ?, ?, '본문')",
        [(i, str(i), n, c, lv, d, y, h) for i, n, c, lv, d, y, h in ROWS],
    )
    db.commit()
    db.row_factory = sqlite3.Row
    return db


def test_court_label_gives_the_full_date_and_drops_a_level_the_name_states():
    assert ps.court_label("대법원", "대법원", "2012-02-16", 2012) == "대법원 2012-02-16"
    assert ps.court_label("헌법재판소", "헌재", "2018-06-28", 2018) == "헌법재판소 2018-06-28"
    assert ps.court_label("서울고등법원", "2심", "2019-05-02", 2019) == "서울고등법원 2심 2019-05-02"
    assert ps.court_label("부산고등법원", "2심", None, 2018) == "부산고등법원 2심 2018"   # date unknown


def test_hydrate_keeps_the_order_and_filters_by_court_level_and_court(tmp_path):
    db = small_db(tmp_path / "t.db")
    matches = ps._hydrate(db, [4, 1, 3, 8, 7], None, None, None, cap=None)
    assert [m["id"] for m in matches] == [4, 1, 3, 8, 7]
    assert [m["id"] for m in ps._hydrate(db, [1, 3, 4], "대법원", None, None, cap=None)] == [1, 4]
    assert [m["id"] for m in ps._hydrate(db, [1, 3, 4], "2심", None, None, cap=None)] == [3]
    # The court filter takes a part of the name, spaces aside: the district court with its branch, or the branch.
    assert [m["id"] for m in ps._hydrate(db, [7, 8], None, None, None, cap=None, court_name="수원지방법원")] == [7, 8]
    assert [m["id"] for m in ps._hydrate(db, [7, 8], None, None, None, cap=None, court_name="수원지방법원성남지원")] == [8]
    card = ps._format_response_md({"status": "ok", "matches": matches[1:3]}) + "\n"
    assert "  court: 대법원 1993-02-26\n" in card and "  court: 부산고등법원 2심 2018\n" in card


def test_the_judgment_reader_gives_the_court_and_date_to_the_model_and_the_sub_agent(tmp_path, monkeypatch):
    db_path = tmp_path / "t.db"
    small_db(db_path).close()
    monkeypatch.setenv("HARNESS_DB", str(db_path))
    prompts = []

    class Reader:
        async def run(self, prompt, **kwargs):
            prompts.append(prompt)
            return type("R", (), {"output": type("D", (), {"summary": "요약", "not_in_text": False})()})()

    class Ctx:
        deps = HarnessDeps(dive_subagent=Reader())

    out = asyncio.run(dive.precedent_dive(Ctx(), case_id=4, question="법리"))
    assert "- court: 대법원 2012-02-16" in out
    assert "(사건번호: 2011다52727, 대법원 2012-02-16)" in prompts[0]


def test_a_preview_anchors_on_the_longest_word_and_shows_no_images():
    head = "![](/case-img/1/p1_1.png#w=50&px=525x81)\n\n【사건】 2008고정7012 폭행\n【판결선고】 2008년 12월\n\n"
    body = ("이유\n피고인은 2008. 10. 1. 22:00경 서울 종로구에 있는 공원 앞 도로에서 지나가는 사람들이 보는 가운데 "
            "공연히 음란한 행위를 하였다. ![](/case-img/1/p2_1.png#h=12)이에 처벌한다.")
    seg = ps._excerpt_around(head + body, ["음란한", "음란", "년"])
    assert seg.startswith("…") and "음란한 행위를 하였다. 이에 처벌한다." in seg and "case-img" not in seg
    assert ps._excerpt_around(head, ["년"]) is None
    # A snippet that starts or ends inside an image notation keeps none of it.
    raw = "…256/p2_2.png#w=19&px=252x74) 이유 ⟦사기⟧ 피해 ![](/case-img/2/p3_1.png#h=9) 금액 ![](/case-img/…"
    assert ps._drop_images(raw) == "…256/p2_2.png#w=19&px=252x74) 이유 ⟦사기⟧ 피해  금액 ![](/case-img/…"
    assert ps._IMAGE_PIECE.sub("…", ps._drop_images(raw)) == "… 이유 ⟦사기⟧ 피해  금액 …"


def test_a_judgment_with_a_summary_shows_it_whole_in_place_of_the_issues_and_the_excerpt():
    def card(holdings, summary):
        m = {"id": 1, "_holdings": holdings, "_summary": summary}
        ps._set_preview(m, "…본문 발췌…", "original_text_excerpt")
        ps._set_headnotes(m)
        ps._drop_preview_internals(m)
        shown = ps._format_response_md({"status": "ok", "matches": [m]})
        assert shown.endswith(ps._jev_card(m))      # Jev scores the card the model reads
        return shown

    issues = "[1] 첫째 쟁점\n[2] 둘째 쟁점"
    shown = card(issues, "[1] 첫째 판단<br/>  [2] 둘째 판단")
    assert shown.endswith("  summary: [1] 첫째 판단 [2] 둘째 판단\n  summary_kind: 공식 요약(판결요지)")
    assert "holding" not in shown and "preview" not in shown
    # The issues alone come whole, with the excerpt; a summary without issues decided leaves the card to the excerpt.
    shown = card(issues, None)
    assert "  holding: [1] 첫째 쟁점 [2] 둘째 쟁점\n" in shown and "  preview: …본문 발췌…\n" in shown
    shown = card(None, "과세관청의 요지")
    assert "summary" not in shown and "holding" not in shown and "  preview: …본문 발췌…\n" in shown
    # Headnotes over the cap are cut and say so.
    assert f"  summary: {'가' * ps.HEADNOTE_MAX_CHARS}…\n" in card(issues, "가" * (ps.HEADNOTE_MAX_CHARS + 500))
    assert f"  holding: {'가' * ps.HEADNOTE_MAX_CHARS}…\n" in card("가" * (ps.HEADNOTE_MAX_CHARS + 500), None)


class _Reader:
    """A judgment reader that returns a fixed result and counts its calls."""

    def __init__(self, summary="요약", not_in_text=False):
        self.result, self.calls = type("D", (), {"summary": summary, "not_in_text": not_in_text})(), 0

    async def run(self, prompt, **kwargs):
        self.calls += 1
        return type("R", (), {"output": self.result})()


def _dive(reader, case_id, question="법리"):
    ctx = type("Ctx", (), {"deps": HarnessDeps(dive_subagent=reader)})()
    return asyncio.run(dive.precedent_dive(ctx, case_id=case_id, question=question))


def test_the_missing_mark_of_the_judgment_reader_holds_when_content_follows_it(tmp_path, monkeypatch):
    """12/9: the sub-agent sets not_in_text when part of what was asked is missing and answers the rest (37 of the 38
    flagged results on record), so the mark does not say the judgment has no answer."""
    db_path = tmp_path / "t.db"
    small_db(db_path).close()
    monkeypatch.setenv("HARNESS_DB", str(db_path))
    out = _dive(_Reader("> 원심의 판단은 정당하다.\n선고형은 판결문에 없다.", not_in_text=True), 4)
    assert "## 질문한 것 중 판결문에 없는 내용이 있음\n## 판결문 확인 결과\n" in out and "답 없음" not in out
    assert "\n> 원심의 판단은 정당하다.\n" in out
    assert "판결문에 없는 내용" not in _dive(_Reader(), 4)


def test_an_answer_without_a_judgment_says_what_to_do_and_gives_no_url(tmp_path, monkeypatch):
    """12/9: an unknown id came back with the url of a judgment that does not exist, and with no guidance; the
    evaluation's block wrapper answers a blocked id with the same `not_found` response."""
    db_path = tmp_path / "t.db"
    small_db(db_path).close()
    monkeypatch.setenv("HARNESS_DB", str(db_path))
    reader = _Reader()
    unknown = _dive(reader, 999)
    assert unknown == ("## status: not_found\n- message: 이 DB에 이 id 의 판결이 없습니다 — precedent_search 결과의 id 를 "
                       "넣으세요.\n## case\n- id: 999")
    assert unknown == dive._format_response_md({"status": "not_found", "case_id": 999})    # the block wrapper's call
    no_question = _dive(reader, 4, question=" ")
    assert no_question == "## status: missing_input\n- message: case_id 와 question 이 모두 필요합니다.\n## case\n- id: 4"
    assert reader.calls == 0 and "url" not in unknown + no_question
    assert "- url: https://lawful.crow-tit.com/cases/4\n" in _dive(reader, 4)      # a judgment that was read keeps it


def test_a_judgment_without_text_is_reported_as_unread(tmp_path, monkeypatch):
    """214 judgments have no text. The response said 'not in the judgment' under the heading of a reading; it is an
    unread judgment, as a failed reading is."""
    db_path = tmp_path / "t.db"
    db = small_db(db_path)
    db.execute("UPDATE prec_cases SET content_md = NULL WHERE id = 3")
    db.execute("UPDATE prec_cases SET content_md = '  ' WHERE id = 7")
    db.commit()
    db.close()
    monkeypatch.setenv("HARNESS_DB", str(db_path))
    reader = _Reader()
    for case_id, number in ((3, "2018누10258"), (7, "2016고단1667")):
        out = _dive(reader, case_id)
        assert out.startswith("## status: no_text\n- message: 이 DB에 이 판결의 판결문 본문이 없습니다 — 이 판결문은 읽지 "
                              "못한 것으로 보고, 판례 검색의 발췌로 답하거나 다른 판례를 확인하세요.\n## case\n")
        assert f"- case_no: {number}\n" in out and "판결문 확인 결과" not in out and "없는 내용" not in out
    assert reader.calls == 0


def test_the_descriptions_promise_what_the_two_judgment_tools_return():
    """12/9: 19% of the recorded readings run over 1,000 characters (the cap is 2,400), and a summary over 3,000
    characters is cut."""
    assert "1,000자\n    안팎으로" in dive.precedent_dive.__doc__ and "이내" not in dive.precedent_dive.__doc__
    assert "판결요지(summary)가 있는 판결은 판결요지가 오고" in ps.precedent_search.__doc__


def _search(**args):
    """precedent_search on the sample database."""
    return ps.precedent_search(type("Ctx", (), {"deps": HarnessDeps(dive_subagent=None)})(), **args)


def test_a_case_number_is_read_in_the_form_the_tool_writes_joined_cases():
    """12/9: the `case_no:` line of a joined case ('2020고단4014, 2021고단853(병합)', 5.8% of the judgments in recorded
    results) put back into case_number was answered 'could not read a case number'."""
    read = ps._extract_case_number
    assert read("2020고단4014, 2021고단853(병합)") == "2020고단4014" and read("2017두61508(본소)") == "2017두61508"
    assert read("2013고합31, 42(병합)") == "2013고합31"
    assert read("대법원 2020. 6. 11. 2017두61508") == read("2020년 6월 11일 2017두61508") == "2017두61508"
    assert read("대법원 2010. 5. 26. 선고 2010다89012 판결") == read("2010다89012 전원합의체 판결") == "2010다89012"
    assert read("민법 제750조 제2항") is None and read("2016두") is None and read("없는번호") is None
    assert "- id: 229060\n" in _search(case_number="2013고단401·2013고단2098(병합)")


def test_a_query_that_is_a_case_number_is_looked_up_as_one():
    """12/9: the tool saw that the query was a case number, told the model to call again with case_number, and listed
    seven judgments found by its letters."""
    by_query, by_number = _search(query="2011고정6008"), _search(case_number="2011고정6008")
    assert by_query == by_number and "- id: 229087\n" in by_query and "note" not in by_query
    # a word of that shape — no judgment has such a case code — is then searched as words, and said so
    word = _search(query="12월31")
    assert "사건번호 '12월31' 에 해당하는 판례를 찾지 못했습니다" in word and "- id: " in word
    assert "아래는 query 의 낱말로 찾은 판례입니다" in word
    # a case number the database does not hold is not: the words would bring the judgments that cite the number
    absent = _search(query="2099다99999")
    assert absent == _search(case_number="2099다99999") == _search(query="2099다99999", case_number="2099다99999")
    assert "사건번호 '2099다99999' 에 해당하는 판례를 찾지 못했습니다" in absent and "## matches: (없음)" in absent
    assert "사건번호를 확인하거나 낱말(query)로 다시 찾으세요." in absent
    # a number that is a case here but outside the conditions keeps its own answer
    outside = _search(query="2011고정6008", court_level="대법원")
    assert "판례는 있으나 지정한 심급·법원·연도 조건에 맞지 않습니다. 조건을 빼고 다시 부르세요." in outside
    assert "## matches: (없음)" in outside
    assert "## matches\n" in _search(query="2011고정6008 폭행")        # a number among other words stays a word search


def test_the_guidance_calls_the_query_words_as_its_description_does():
    """The description takes the words of facts, issues and charges; five lines of guidance said 'fact words only'."""
    outs = [_search(), _search(query="가"), _search(case_number="2016두"), _search(case_number="2099다99999")]
    assert all("사실관계" not in o for o in outs)
    assert outs[0] == "## status: error\n- message: query(낱말)나 case_number(사건번호) 중 하나는 필요합니다."
    assert outs[3].endswith("사건번호를 확인하거나 낱말(query)로 다시 찾으세요.\n## matches: (없음)")


def test_the_excerpt_that_stands_in_says_it_was_cut():
    """12/9: the head of the summary shown when no excerpt matched was cut at 200 characters without the `…` every
    other field ends with when cut."""
    out = _search(case_number="2011고정6008")       # a lower-court judgment without a summary: the head of its text
    preview = next(line for line in out.splitlines() if line.startswith("  preview: "))
    assert preview.endswith("…") and len(preview) <= len("  preview: ") + ps.PREVIEW_FALLBACK_CHARS + 1
    assert "  preview_kind: 원문 발췌" in out


def test_the_ai_summary_a_database_still_holds_is_not_searched():
    """12/16: the AI-written summary (generated_summary) is no longer read. A database built before then still indexes
    it as a fifth column; a judgment the words hit only there is not found, and the cards carry no AI summary."""
    db = sqlite3.connect(":memory:")
    db.row_factory = sqlite3.Row
    cols = "case_name, content_md, summary, reference_statute, generated_summary"
    db.execute(f"CREATE TABLE prec_cases (id INTEGER PRIMARY KEY, {cols})")
    db.execute(f"CREATE VIRTUAL TABLE prec_cases_fts USING fts5({cols}, content='prec_cases', content_rowid='id',"
               " tokenize='trigram')")
    db.executemany("INSERT INTO prec_cases VALUES (?, ?, ?, NULL, NULL, ?)",
                   [(1, "사기", "피고인은 사기를 저질렀다", "횡령죄가 성립한다"), (2, "횡령", "피고인은 횡령죄를 저질렀다", None)])
    db.execute("INSERT INTO prec_cases_fts(prec_cases_fts) VALUES ('rebuild')")
    match = ps._or_match("횡령죄")
    assert ps._rank(db, "prec_cases_fts", ps.BM25_WEIGHTS, match, 10, {}) == [2]
    assert [source for _, source in ps._fts_snippets(db, [1, 2], match).values()] == ["original_text_excerpt"]
    assert "AI" not in "".join(ps._PREVIEW_KINDS.values())


def test_no_result_under_a_condition_names_the_conditions():
    """12/9: a word search that found nothing under a court, level or year condition said only '(없음)', while the
    case-number lookup says the conditions did not fit."""
    said = "- message: 지정한 심급·법원·연도 조건에 맞는 판례 가운데 query 의 낱말이 든 것이 없습니다."
    assert said in _search(query="손해배상", year_from=2030) and said in _search(query="손해배상", court_level="헌재",
                                                                                court_name="수원")
    assert said in _search(query="손해배상", year_from=2025, year_to=2010)
    assert _search(query="가나다라마바사아자차카타파하헿") == "## status: ok\n## matches: (없음)"     # no condition
    dropped = _search(query="가나다라마바사아자차카타파하헿", court_name="없는법원")           # a condition that was dropped
    assert said not in dropped and "빼고 찾았습니다" in dropped
    assert "message" not in _search(query="손해배상", court_name="수원")
    # A case number that missed, with a query that finds nothing: the note does not point at results below.
    both = _search(case_number="2099다99999", query="손해배상", year_from=2030)
    assert said in both and "아래는" not in both and "사건번호 '2099다99999' 에 해당하는 판례를 찾지 못했습니다" in both
    assert "아래는 query 의 낱말로 찾은 판례입니다" in _search(case_number="2099다99999", query="손해배상")


def test_a_reordering_that_failed_is_said(monkeypatch):
    """The description promises the judgments deciding the issue first; a failed request left the word order with no
    sign (2 of 790 recorded reorderings)."""
    note = "- note: issue 로 순서를 정하지 못했습니다 — 아래는 query 의 낱말로만 정한 순서입니다"
    args = {"query": "손해배상 불법행위", "issue": "불법행위로 인한 손해배상 책임이 인정되는가"}
    plain = _search(query=args["query"])
    monkeypatch.setattr(ps, "USE_JEV", True)
    monkeypatch.setattr(ps, "_jev_scores", lambda issue, cards: (None, "timeout"))
    failed = _search(**args)
    assert note in failed and failed.replace(note + "\n", "") == plain
    monkeypatch.setattr(ps, "_jev_scores", lambda issue, cards: ([float(n) for n in range(len(cards))], "ok"))
    ordered = _search(**args)
    assert "note" not in ordered and ordered != plain


def test_the_sub_agent_reads_one_length_and_each_rule_once():
    """12/9: the output schema carried maxLength 2400 beside the instructed 1,000 characters, and the instructions
    repeated the schema in an output section. The cap still cuts an overrun."""
    schemas = importlib.import_module("lawful_mcp.harness_local.schemas")
    prompt = importlib.import_module("lawful_mcp.harness_local.prompts").DIVE_PROMPT
    summary = schemas.DiveResult.model_json_schema()["properties"]["summary"]
    assert "maxLength" not in summary and "1,000자 이내" in summary["description"]
    cut = schemas.DiveResult(summary="가" * 3000, not_in_text=False).summary
    assert len(cut) == schemas.DIVE_SUMMARY_MAX_CHARS and cut.endswith("…")
    assert "## 출력" not in prompt and prompt.count("1,000자") == 1 and prompt.count("not_in_text") == 1
    assert prompt.count("참조 판례를 빼거나 다른 판례로 바꾸지 않습니다") == 1


def test_a_word_search_keeps_its_conditions_with_the_cards_read_unfiltered():
    """The court and year conditions apply inside the two rankings; the cards are then read by id alone."""
    out = _search(query="손해배상", court_name="수원", court_level="2심", year_from=2020)
    courts = [line for line in out.splitlines() if line.startswith("  court: ")]
    assert courts and all(c.startswith("  court: 수원고등법원 2심 202") for c in courts)
    levels = [line for line in _search(query="손해배상", court_level="헌재").splitlines() if line.startswith("  court: ")]
    assert levels and all(c.startswith("  court: 헌법재판소 ") for c in levels)
