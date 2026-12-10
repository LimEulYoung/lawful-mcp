"""The database tools and the Agent API pieces on the sample database — no network, no model calls."""

import asyncio
import importlib
import inspect
import re
import sqlite3
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest
from lawful_mcp.harness_local import agent_api
from lawful_mcp.harness_local.agents import TOOLS
from lawful_mcp.harness_local.deps import HarnessDeps
from lawful_mcp.harness_local.tools.sentencing_search import charge_id

TOOL = {t.__name__: t for t in TOOLS}


class Ctx:
    deps = HarnessDeps(dive_subagent=None)


def call(name, **args):
    out = TOOL[name](Ctx(), **args)
    return asyncio.run(out) if inspect.isawaitable(out) else out


def read(*charges, date=None, **sizes):
    """The sentencing data of official charge names, by their ids."""
    return call("sentencing_read", charge_ids=[charge_id(c) for c in charges], offense_date=date, **sizes)


def test_tools_are_the_six_database_tools():
    assert sorted(TOOL) == [
        "precedent_dive",
        "precedent_search",
        "sentencing_read",
        "sentencing_search",
        "statute_read",
        "statute_search",
    ]


@pytest.mark.parametrize(
    "name, args",
    [
        ("statute_search", {"query": "형법 제347조"}),
        ("statute_read", {"statute_id": 468, "articles": ["1"]}),
        ("precedent_search", {"query": "불법행위 손해배상 책임"}),
        ("precedent_search", {"query": "사기죄 기망행위", "court_level": "대법원"}),
        ("sentencing_search", {"query": "사기"}),
        ("sentencing_read", {"charge_ids": [charge_id("사기")], "offense_date": None}),
        ("sentencing_read", {"charge_ids": [charge_id("사기"), charge_id("폭행")], "offense_date": "2020.1.1"}),
    ],
)
def test_database_tools_answer(name, args):
    assert call(name, **args).startswith("## status: ok")


def test_search_lists_judgments():
    assert "- id: " in call("precedent_search", query="불법행위 손해배상 책임")


def test_unknown_judgment_is_missing_without_a_model_call():
    assert call("precedent_dive", case_id=999999999, question="법리").startswith("## status: not_found")


def test_dive_failure_is_reported_without_sharing_the_main_usage():
    """A failed summary request leaves the judgment unread instead of failing the item; the sub-agent has its own usage."""
    seen = []

    class Failing:
        async def run(self, prompt, **kwargs):
            seen.append(kwargs)
            raise RuntimeError("HTTP 429")

    class FailingCtx:
        deps = HarnessDeps(dive_subagent=Failing())

    out = asyncio.run(TOOL["precedent_dive"](FailingCtx(), case_id=205021, question="법리"))
    assert out.startswith("## status: error") and "읽지 못한 것으로" in out and seen == [{}]


def test_today_hint():
    now = datetime(2026, 10, 31, 14, tzinfo=ZoneInfo("Asia/Seoul"))
    assert agent_api.today_hint(now) == "\n\n[오늘: 2026년 10월 31일 (토) 오후]"


def test_no_text_points_to_web_tools():
    """The harness has no web tools, so no tool text may send the model to one."""
    from lawful_mcp.harness_local.tools import statutes

    texts = [statutes._UNSUPPORTED_UNIT_HINT] + [t.__doc__ or "" for t in TOOLS]
    assert not [t for t in texts if "web_search" in t or "web_fetch" in t]


def test_same_probation_text_keeps_the_quadrant_of_its_table():
    from lawful_mcp.harness_local.deps import open_db
    from lawful_mcp.harness_local.tools.sentencing_guideline import read_catalog

    with open_db() as conn:
        catalog = read_catalog(conn, 39)
    variants = {f.group: f for f in catalog["probation"] if f.text == "처벌불원 또는 실질적 피해 회복(공탁 포함)"}
    for group, section in ((("일반", "긍정"), "집행유예 기준표 1"), (("주요", "긍정"), "집행유예 기준표 3")):
        assert variants[group].note.startswith(section)


def test_sentencing_read_takes_ids_a_date_and_sizes():
    from pydantic_ai import Tool

    tool = Tool(TOOL["sentencing_read"])
    schema = tool.tool_def.parameters_json_schema
    # the comparables' year is the offense's; the sizes (12/6) and a stated prior record (12/7) split the statistics
    assert set(schema["properties"]) == {"charge_ids", "offense_date", "amount_won", "blood_alcohol", "treatment_days",
                                         "prior_record"}
    assert schema["properties"]["charge_ids"] == {**schema["properties"]["charge_ids"], "type": "array",
                                                  "items": {"type": "string"}}
    # 12/8: an optional date was left out by 12% of the recorded calls, a required argument by none — the date is
    # required and null is its answer when the facts give none
    assert schema["required"] == ["charge_ids", "offense_date"]
    assert schema["properties"]["offense_date"]["anyOf"] == [{"type": "string"}, {"type": "null"}]
    validate = tool.function_schema.validator.validate_python
    one = charge_id("사기")
    for sent in (one, [one], f'["{one}"]'):
        assert validate({"charge_ids": sent, "offense_date": None})["charge_ids"] == [one]
    for sent in (True, "있음", "예", "true"):
        assert validate({"charge_ids": one, "offense_date": None, "prior_record": sent})["prior_record"] is True
    with pytest.raises(Exception, match="offense_date"):
        validate({"charge_ids": [one]})
    assert read("사기", "사기") == read("사기")
    search = Tool(TOOL["sentencing_search"])
    assert search.tool_def.parameters_json_schema["properties"] == {
        "query": {**search.tool_def.parameters_json_schema["properties"]["query"], "type": "string"}}
    assert search.function_schema.validator.validate_python({"query": ["사기"]})["query"] == "사기"


def test_several_charges_are_one_response():
    out = read("도로교통법위반(음주운전)", "도로교통법위반(무면허운전)")
    assert out.startswith("## status: ok") and out.count("## status:") == 1
    assert out.count("## 양형 판단 규칙") == 1 and "6. 죄가 여럿이면" in out and "상상적 경합" in out
    assert "## 죄: 도로교통법위반(음주운전)" in out and "## 죄: 도로교통법위반(무면허운전)" in out
    assert "## 양형기준 — 교통범죄 — 위 도로교통법위반(음주운전) 항목과 같다" in out  # one guideline, shown once
    assert out.count("## 권고 형량범위 — 범죄유형별") == 1
    assert "## 죄 조합별 (1심)" in out and "- 도로교통법위반(음주운전)만:" in out
    for gone in ("- id=", "statute_choice", "branch_key", "guideline_type", "다시 불러"):
        assert gone not in out, gone


def test_one_id_that_is_not_the_searchs_refuses_the_whole_call():
    # 12/8: reading the known charges and naming the unknown one in the text let a charge of the case drop out
    out = call("sentencing_read", charge_ids=[charge_id("사기"), "폭행"], offense_date="2020.1.1")
    assert out.startswith("## status: unknown_id") and "- 읽지 못한 id: 폭행\n" in out
    assert "sentencing_search 결과의 id 를 적힌 그대로" in out and "## 양형 판단 규칙" not in out and "## 죄:" not in out
    assert call("sentencing_read", charge_ids=[], offense_date=None).startswith("## status: unknown_id")


def test_each_guideline_of_a_charge_is_shown():
    # 상표법위반: §232 ① (perjury) and §230 (IP infringement) fall under different guidelines.
    out = read("상표법위반")
    heads = re.findall(r"(?m)^## 양형기준 — (.+)$", out)
    assert len(heads) == 2 and any("위증" in h for h in heads) and any("지식재산" in h for h in heads)
    assert out.count("## 권고 형량범위 — 범죄유형별") == 2


def test_candidates_the_table_cannot_settle_are_named_with_the_reason():
    out = read("상습절도")
    assert re.search(r"(?m)^  · 원범죄 형법 §331의2.*: 법정형을 정하지 못했다 — 이 DB에 원범죄\(형법 §331의2\)의 법정형이 없다$", out)
    for gone in ("branch_key", "reference_choice", "재호출"):
        assert gone not in out, gone


def test_a_candidate_without_a_range_is_unsettled_not_a_row_without_imprisonment():
    # 성폭력처벌법 §7 ④: 「형법」 제299조의 죄는 제1항부터 제3항까지의 예에 따라 — the table holds no range of its own.
    out = read("성폭력범죄의처벌등에관한특례법위반(13세미만미성년자강간)")
    assert "자유형 — · 벌금 —" not in out
    assert re.search(r"(?m)^  · .*제299조.*: 법정형을 정하지 못했다 — 이 DB에 형의 범위가 없다", out)
    assert ": 자유형 120월(10년) 이상 · 무기" in out   # a candidate with a range stays a row; no stated maximum, none shown


def test_two_spellings_of_one_charge_are_one_id():
    assert f"- id: {charge_id('사기')} · " in call("sentencing_search", query="사기죄")
    both = read("사기", "사기미수")   # the suffix makes it another charge
    assert "## 죄: 사기\n" in both and "## 죄: 사기미수" in both
    assert f"- id → 죄명: {charge_id('사기')} → 사기 · {charge_id('사기미수')} → 사기미수\n" in both


def test_a_habitual_offence_raises_both_bounds_and_says_it_is_applied():
    # 대법원 2016도18194: 상습특수상해 = 특수상해(1년 이상 10년 이하) × 1.5 at both bounds.
    out = read("상습특수상해")
    assert "  · 원범죄 형법 §258의2 ① — 특수상해, 특수존속상해: (원범죄의 형 ×1.5 반영) 자유형 18~180월(1년6월~15년)" in out
    assert "이미 반영된 것이니 다시 가중하지 않는다" in out


def test_a_source_article_is_split_where_its_paragraphs_differ():
    # 형법 §257: ① 상해 7년 이하, ② 존속상해 10년 이하 — the first row alone gave 상습존속상해 the 상해 range.
    out = read("상습존속상해")
    assert "  · 원범죄 형법 §257 ① — 상해: (원범죄의 형 ×1.5 반영) 자유형 126월(10년6월) 이하 · 벌금 15,000,000원 이하" in out
    assert "  · 원범죄 형법 §257 ② — 존속상해: (원범죄의 형 ×1.5 반영) 자유형 180월(15년) 이하" in out
    # 형법 §301의2: 살해 and 치사 share the article and no paragraph tells them apart — a line per penalty, named.
    minor = read("미성년자의제강간")
    assert "  · 원범죄 형법 §301의2 [강간등살인]: (원범죄의 형과 같다) 무기 · 사형" in minor
    assert "  · 원범죄 형법 §301의2 [강간치사, 강제추행치사]: (원범죄의 형과 같다) 자유형 120월(10년) 이상 · 무기" in minor


def test_a_suffix_is_named_not_applied():
    out = read("사기방조")
    assert "죄명의 '방조': 아래 법정형은 정범의 형이다 — 방조는 형법 §32 ② 필요적 감경" in out
    assert "자동 반영" not in out
    # an accomplice's sentences are a sample of their own, not the principal's
    assert "## 죄 조합별 (1심) — 입력한 죄: 사기방조\n" in out


def test_the_rules_keep_what_answers_use_and_state_it_once():
    out = read("사기")
    rules = out[out.index("## 양형 판단 규칙"):out.index("## 죄: 사기")]
    for text in ("형종 선택", "벌금을 고르면 양형기준을 적용하지", "이미 반영된 것이니 다시 가중하지 않는다", "장기 ×2",
                 "사후적 경합범이다", "×1.5까지", "합한 것을 넘지 못한다", "단기 중 가장 높은 것", "사형·무기면 그 형으로",
                 "병과한다", "작량감경", "개수로 상쇄", "1/2\n     넓힌다", "처단형의 상한·하한을 따른다", "§62 ①",
                 "주요사유를 일반사유보다 중하게", "상상적 경합, §40", "§37 후단", "1/2과 1/3", "금액을 합산해 유형을",
                 "상한이 없으면(「N월 이상」) 30년", "실제 선고의 형종 비율에서 출발해", "실제 선고에서 가장 많이 선고된 형을 기준으로",
                 "사실관계에 적히지 않은 사정을 없다고 단정하지 않는다"):
        assert text in rules, text
    for gone in ("특수교사", "84도2890", "2016도18194", "순서를 바꿔도"):
        assert gone not in rules, gone
    assert len(rules) < 2_050


def test_catalog_keeps_table_labels_without_type_claims():
    from lawful_mcp.harness_local.deps import open_db
    from lawful_mcp.harness_local.tools.sentencing_guideline import sections

    with open_db() as conn:
        lines = "\n".join(b for _h, b in sections(conn, 42)).split("\n")
    headings = [line for line in lines if line.startswith("[")]
    assert any("가. 자본시장의 공정성" in h for h in headings)
    assert not any("적용:" in h for h in headings)


def test_a_guideline_is_shown_whole_and_once():
    from lawful_mcp.harness_local.deps import open_db
    from lawful_mcp.harness_local.tools.sentencing_guideline import sections

    sa = importlib.import_module("lawful_mcp.harness_local.tools.sentencing_read")
    with open_db() as conn:
        cat = conn.execute("SELECT category_id FROM sg_probation_factors WHERE pole='일반' LIMIT 1").fetchone()[0]
        whole = dict(sections(conn, cat))
        pointer = sa._guideline_sections(conn, [(cat, "## 양형기준 — X", "첫째", [])])
    assert "[일반/" in whole[next(h for h in whole if h.startswith("## 집행유예 참작사유"))]
    assert whole[next(h for h in whole if h.startswith("## 일반양형인자"))].startswith("[")
    assert not any("생략" in b for b in whole.values())
    assert pointer == [("## 양형기준 — X — 위 첫째 항목과 같다", "")]   # a guideline shown once stays a pointer


def test_section_letters_match_what_the_tool_counts():
    from lawful_mcp.harness_local.deps import open_db
    from lawful_mcp.harness_local.tools.sentencing_guideline import read_catalog, section_tags

    with open_db() as conn:
        for (cat,) in conn.execute("SELECT DISTINCT category_id FROM sg_subtypes").fetchall():
            leaves = {r[0] for r in conn.execute(
                "SELECT id FROM sg_subtypes WHERE category_id=? AND type_criterion IS NOT NULL", (cat,))}
            tags = section_tags(conn, cat)
            special = [f for f in read_catalog(conn, cat)["guideline"] if f.special]
            for f in special:
                if f.note:
                    assert set(f.note.split("·")) == {tags[t] for t in f.types}, (cat, f.text)
                    assert f.types == {t for t in leaves if tags.get(t) in f.note.split("·")}, (cat, f.text)
                else:
                    assert f.types == leaves, (cat, f.text)
            # lawful-mcp: the bundled sample carries the corrected guideline tables, where the 성범죄 injury sections
            # (G–I) have no factor rows of their own — a note under their range tables names the table to use.
            for leaf in leaves - {t for t, tag in tags.items() if cat == 28 and tag in "GHI"}:   # every other type keeps factors to choose from
                assert any(leaf in f.types for f in special), (cat, leaf)


def test_a_court_name_no_court_has_is_dropped_with_a_note():
    out = call("precedent_search", query="사기 편취", court_name="경기고등")
    assert "court_name '경기고등' 에 맞는 법원이 없어 빼고 찾았습니다" in out and "## matches: (없음)" not in out
    assert "빼고 찾았습니다" not in call("precedent_search", query="사기 편취", court_name="서울")


def test_a_court_name_takes_the_courts_short_and_spaced_spellings():
    ps = importlib.import_module("lawful_mcp.harness_local.tools.precedent_search")
    for name in ("의정부지방법원", "의정부지법"):   # sample.db: 의정부지방법원 2025나204080
        out = call("precedent_search", case_number="2025나204080", court_name=name)
        assert "id: 234954" in out and "조건에 맞지 않습니다" not in out, name
    conn = sqlite3.connect(":memory:")
    conn.executescript("""CREATE TABLE prec_meta(court_name TEXT);
      INSERT INTO prec_meta VALUES('서울고등법원'),('수원지방법원'),('수원지방법원 성남지원'),('대법원');""")
    match = ps._COURT_MATCH.format(col="court_name")

    def names(name):
        key = ps._check_court_name(conn, name)[0]
        return {r[0] for r in conn.execute(f"SELECT court_name FROM prec_meta WHERE {match}", (key,))} if key else None

    assert names("서울고등법원") == names("서울고법") == names("서울 고등") == names("서울고등법원(춘천)") == {"서울고등법원"}
    assert names("수원지방법원 성남지원") == names("수원지법 성남지원") == names("성남지원") == {"수원지방법원 성남지원"}
    assert names("수원") == {"수원지방법원", "수원지방법원 성남지원"}
    assert names("대법원") == {"대법원"} and names("경기고등") is None


def test_a_statute_search_of_only_short_words_says_the_text_was_not_searched():
    # The article index is trigram: two-character words match no text, so the list comes from names alone.
    assert "'절도': 두 글자 이하 낱말은 조문 본문에서 찾지 못합니다" in call("statute_search", query="절도")
    # a statute name, a word the text index can match, a statute named with the word (its own text is read)
    for query in ("민법", "상습범", "국세기본법 가산세", "형법 절도"):
        assert "두 글자 이하" not in call("statute_search", query=query), query


def test_a_statute_search_whose_words_no_article_holds_says_the_list_is_by_name():
    by_name = "조문 본문에서 맞는 조문을 찾지 못해, 법령 이름으로만 찾았습니다."
    assert by_name in call("statute_search", query="소득 없는낱말이다")
    assert "- message:" not in call("statute_search", query="상습범")  # found in the text


def test_a_statute_search_reads_the_statute_it_names_for_words_the_index_did_not_find():
    # Two-character words, which the trigram index cannot find: the named statute's articles are read for them.
    out = call("statute_search", query="형법 절도")
    assert ("- message: 「형법」에서 낱말('절도')이 든 조문 4개: 제329조(절도), 제330조(야간주거침입절도), 제331조(특수절도), "
            "제335조(준강도)\n") in out
    assert "- statute_id=34292 · 형법 (법률) · 2026-10-02 시행\n  검색어가 든 조문: 제329조(절도) 타인의 재물을 절취한 자는" in out
    # No article holds every word: the articles holding the most, one with a word in its title first.
    out = call("statute_search", query="형법 상습 절도 야간")
    assert ("「형법」에 낱말('상습'·'절도'·'야간')이 모두 든 조문이 없어, 그중 2개가 든 조문 2개를 보입니다: "
            "제330조(야간주거침입절도), 제331조(특수절도)\n") in out and "  검색어가 든 조문: 제330조(야간주거침입절도)" in out
    out = call("statute_search", query="민법 시효")   # more than five: the rest are counted
    assert "「민법」에서 낱말('시효')이 든 조문 35개: 제162조(채권, 재산권의 소멸시효)," in out and "제166조(소멸시효의 기산점) 외 30개\n" in out
    # No article of the named statute holds a word as written: said of the wording, with where to look next.
    for query, said in (("형법 간통", "「형법」의 조문에 낱말('간통')이 쓰인 그대로는 없습니다(띄어쓰기가 다르면 찾지 못하고, "
                                  "부칙·별표는 읽지 않습니다). 조문에 나올 다른 낱말로 찾거나 "
                                  "statute_read(statute_id=34292)로 조문 제목을 보세요.\n"),
                        ("민법 없는낱말이다", "「민법」의 조문에 낱말('없는낱말이다')이 쓰인 그대로는 없습니다(")):
        out = call("statute_search", query=query)
        assert said in out and "검색어가 든 조문" not in out and "법령 이름으로만" not in out, query
    # A middle dot in the text does not hide a word ('부과징수' is written '부과ㆍ징수'); a branch article is labelled.
    out = call("statute_search", query="도로교통법 과태료 부과징수")
    assert "「도로교통법」에서 낱말('과태료'·'부과징수')이 모두 든 조문 1개: 제161조(과태료의 부과ㆍ징수 등)\n" in out
    assert "제161조의2(과태료 납부방법 등)" in call("statute_search", query="도로교통법 과태료")
    # One syllable and bare numbers are not read for; with no other word the search says what it said before.
    assert "「형법」에서 낱말('절도')이 든 조문 4개" in call("statute_search", query="형법 절도 자 10")
    assert "'자': 두 글자 이하 낱말은" in call("statute_search", query="형법 자")
    # On a date the articles in force then are read (the Constitution has had one version since 1988).
    out = call("statute_search", query="대한민국헌법 평등", offense_date="2000.1.1")
    assert "「대한민국헌법」에서 낱말('평등')이 든 조문 4개: 제11조, 제36조, 제41조, 제67조\n" in out and "  검색어가 든 조문: 제11조 " in out
    # What the index found in other laws' text (some of the words together) is said after the reading, as theirs.
    out = call("statute_search", query="민법 해고예고 서면통지 사용자")
    assert "- message: 「민법」에 낱말('해고예고'·'서면통지'·'사용자')이 모두 든 조문이 없어, 그중 1개가 든 조문 " in out
    assert " · 목록의 다른 법령: 조문 본문에 '해고예고'·'서면통지'·'사용자'가 모두 든 조문이 없어, 그중 2개가 함께 든" in out
    # An article the index found in the named statute is shown as before, with no message.
    out = call("statute_search", query="형법 상습범")
    assert "- message:" not in out and "  검색어가 든 조문: 제" in out


def test_source_crimes_are_listed_in_the_penalty_table():
    # The briefing lists every source crime in its table, without the first candidate's choice line.
    brief = read("폭행치사")
    assert "  · 원범죄 형법 §259" in brief and "## 선택 원범죄" not in brief and "statute_choice" not in brief


def test_section_letters_in_the_briefing():
    briefing = read("상해")
    # sample.db keeps the guideline's numbering (「01 일반적인 상해」) until it takes the display patch.
    assert re.search(r'- \[A\] "(?:\d+\.? )?일반적인 상해 1유형"', briefing)
    assert re.search(r'- \[B\] "(?:\d+\.? )?특수상해·누범상해 1유형"', briefing)
    assert "- [B] 비난할만한 범행 동기" in briefing and "- id=" not in briefing


def test_offense_dates_in_korean_forms_and_unreadable_dates():
    from lawful_mcp.harness_local.tools._coerce import to_iso_date

    assert {to_iso_date(d) for d in ("2019. 3. 8.", "2019.3.8.", "2019년 3월 8일", "2019-03-08")} == {"20190308"}
    for name, args in (
        ("statute_read", {"statute_id": 468, "articles": ["1"]}),
        ("statute_search", {"query": "대한민국헌법 제1조"}),
        ("sentencing_read", {"charge_ids": [charge_id("사기")]}),
    ):
        assert call(name, offense_date="작년 봄", **args).startswith("## status: bad_offense_date")


def _versions(*rows):
    """(id, effective_date, change_kind, serial_id) → version rows; serial_id is set on a version loaded whole."""
    keys = ("id", "effective_date", "change_kind", "serial_id")
    return [dict(zip(keys, r, strict=True)) for r in rows]


def test_current_and_point_in_time_versions_are_the_latest_whole_text():
    from lawful_mcp.harness_local.tools.statutes import _pick_current_version

    # The latest whole text in force by the date, whatever its label; a row holding only the articles its amendment
    # changed is no candidate, nor a version not yet in force.
    rows = _versions(
        (1, "20250101", "일부개정", "11"),
        (2, "20251001", "일부개정", "12"),
        (3, "20251101", "일부개정", ""),
        (4, "20270101", "일부개정", "14"),
    )
    assert _pick_current_version(rows, "20251201")["id"] == 2
    # Enactments and full amendments are whole texts; a version loaded whole counts however small; a
    # repeal-and-enactment is a new whole text.
    rows = _versions(
        (1, "19620101", "제정", ""),
        (2, "19920901", "전부개정", ""),
        (3, "19990401", "폐지제정", ""),
        (4, "20050101", "일부개정", "123"),
        (5, "20100101", "일부개정", ""),
        (6, "20250101", "일부개정", "124"),
    )
    assert _pick_current_version(rows, "20000101")["id"] == 3
    assert _pick_current_version(rows, "20200101")["id"] == 4
    # A repeal is passed over for the version in force just before it.
    rows = _versions((1, "19800101", "제정", ""), (2, "19900101", "폐지", "21"))
    assert _pick_current_version(rows, "20200101")["id"] == 1


def test_a_repeal_ends_a_law_until_it_is_enacted_again():
    from lawful_mcp.harness_local.tools.statutes import _is_repealed_at

    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.executescript("""
        CREATE TABLE st_statutes (law_id TEXT, effective_date TEXT, change_kind TEXT);
        CREATE TABLE st_lapsed (law_id TEXT, lapsed_on TEXT);
        INSERT INTO st_statutes VALUES ('A', '19610417', '제정'), ('A', '19631217', '폐지'), ('A', '19980101', '타법개정'),
            ('B', '19500412', '폐지제정'), ('B', '19580125', '타법폐지'), ('B', '19600623', '제정'),
            ('B', '19610428', '일부개정'), ('C', '19120401', '제정');
        INSERT INTO st_lapsed VALUES ('C', '');
    """)
    # An amendment listed after the repeal does not bring the law back; a new enactment does.
    assert _is_repealed_at(conn, "A", None)["effective_date"] == "19631217"
    assert _is_repealed_at(conn, "A", "19700101")["change_kind"] == "폐지"
    assert _is_repealed_at(conn, "A", "19620101") is None
    assert _is_repealed_at(conn, "B", "19590101")["change_kind"] == "타법폐지"
    assert _is_repealed_at(conn, "B", "19620101") is None
    # A law that lost effect on a day the corpus does not know is gone today, with no date; earlier it is not known.
    assert _is_repealed_at(conn, "C", None) == {"effective_date": "", "change_kind": "효력 상실"}
    assert _is_repealed_at(conn, "C", "19300101") is None


def test_search_shows_the_version_in_force_ranked_by_its_law_and_keeps_a_named_repealed_law():
    from lawful_mcp.harness_local.tools.statutes import _drop_repealed, _fold_versions, _rank_name_rows

    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.executescript("""
        CREATE TABLE st_articles (statute_id INTEGER);
        CREATE TABLE st_lapsed (law_id TEXT, lapsed_on TEXT);
        CREATE TABLE statute_aliases (alias TEXT, statute_name TEXT, how TEXT);
        CREATE TABLE st_statutes (law_id TEXT, effective_date TEXT, change_kind TEXT);
        INSERT INTO st_statutes VALUES ('H', '19780131', '제정'), ('H', '20030701', '타법개정'),
            ('H', '20031130', '전부개정'), ('S', '19620115', '제정'), ('S', '20090204', '폐지'),
            ('E', '19620115', '제정'), ('E', '20090204', '폐지'), ('M', '19610101', '제정'),
            ('M', '19870701', '폐지'), ('L', '20090204', '제정');
    """)
    keys = ("id", "law_id", "name", "effective_date", "change_kind", "name_in_query", "fts_hits")

    def rows(*rs):
        return [dict(zip(keys, r, strict=True), short_name=None, name_cover=1, serial_id="1") for r in rs]

    # Asked by its old name, a renamed law shows the version in force, ranked by the name the query named.
    renamed = rows((1, "H", "주택건설촉진법", "19780131", "제정", 7, 0), (2, "H", "주택건설촉진법", "20030701", "타법개정", 7, 0),
                   (3, "H", "주택법", "20031130", "전부개정", 0, 2))
    (now,) = _fold_versions(conn, renamed, None)
    assert now["id"] == 3 and now["name_in_query"] == 7 and now["matched_name"] == "주택건설촉진법"
    (then,) = _fold_versions(conn, renamed, "19900101")
    assert then["id"] == 1 and then["fts_hits"] == 2
    other = rows((20, "T", "지하철도건설촉진법", "19790417", "제정", 0, 0))[0]
    assert _rank_name_rows([other, now], "주택건설촉진법", 10)[0]["id"] == 3
    # A dated or current search keeps the repealed law holding the longest name the query names and drops the ones
    # it only brushes or whose name a law in force holds.
    found = rows((10, "S", "증권거래법", "20090204", "폐지", 5, 0), (11, "E", "증권거래법 시행령", "20090204", "폐지", 0, 0),
                 (12, "L", "자본시장법", "20090204", "제정", 0, 0), (13, "M", "시장법", "19870701", "폐지", 3, 0))
    assert [r["id"] for r in _drop_repealed(conn, found, "20150301", 5)] == [10, 12]
    assert [r["id"] for r in _drop_repealed(conn, found, None, 5)] == [10, 12]
    namesake = found + rows((14, "H", "증권거래법", "20031130", "전부개정", 5, 0))
    assert [r["id"] for r in _drop_repealed(conn, namesake, "20150301", 5)] == [12, 14]


def test_a_dated_lookup_tells_numbers_added_later_from_numbers_that_never_existed():
    from lawful_mcp.harness_local.tools.statutes import _added_article, _format_response_md

    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.executescript("""
        CREATE TABLE st_statutes (id INTEGER, law_id TEXT, effective_date TEXT);
        CREATE TABLE st_articles (statute_id INTEGER, article_no_num INTEGER, article_branch INTEGER, article_text TEXT,
                                  article_eff_date TEXT);
        INSERT INTO st_statutes VALUES (1, 'V', '20000101'), (2, 'V', '20130701'), (3, 'V', '29990101');
        INSERT INTO st_articles VALUES (1, 17, 0, '제17조의2(대손세액공제) …', '20000101'),
            (2, NULL, NULL, '        제2절 공제', '20130701'), (2, 39, 0, '제39조(공제하지 아니하는 매입세액) …', '20130701'),
            (3, 80, 0, '제80조(시행 전) …', '29990101');
    """)
    assert _added_article(conn, "V", "20121116", 39, None) == "20130701"
    assert _added_article(conn, "V", "20121116", 80, None) is None  # not in force yet: the pending rule's case
    resp = {"status": "ok", "mode": "detail", "statute": {"id": 2, "name": "부가가치세법", "kind": "법률"},
            "offense_date": "20121116", "articles": [], "missing": ["39", "41"], "added": {"39": "20130701"}}
    out = _format_response_md(resp)
    assert "- 제39조(2013-07-01 시행 법령부터): 2012-11-16 시점에는 아직 없던 번호입니다" in out
    assert "- 제41조: 현행법령·연혁법령 어디에도 없는 번호입니다." in out


def test_an_article_in_force_since_the_date_is_added_even_when_a_pending_version_amends_it():
    # 행정규제기본법 §8-2 came in 2018 and a pending version amends it; it was reported pending (2026-11-04 pilot).
    import os

    from lawful_mcp.harness_local.tools.statutes import _detail_statute_at_date, _format_response_md

    src = sqlite3.connect(f"file:{os.environ['HARNESS_DB']}?mode=ro", uri=True)
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    for (sql,) in src.execute("SELECT sql FROM sqlite_master WHERE name IN ('st_statutes', 'st_articles', 'st_lapsed')"):
        conn.execute(sql)
    # Versions 1 and 2 hold the whole text (a serial number); 3 and 4 hold only the articles they change.
    for sid, eff, serial in ((1, "20100101", "1"), (2, "20180101", "2"), (3, "20990101", ""), (4, "99990101", "")):
        conn.execute("INSERT INTO st_statutes (id, law_id, name, kind, effective_date, serial_id) "
                     "VALUES (?, 'L', '시험법', '법률', ?, ?)", (sid, eff, serial))
    for sid, num, branch, eff in ((1, 1, 0, "20100101"), (2, 1, 0, "20100101"), (2, 8, 2, "20180101"),
                                  (3, 8, 2, "20990101"), (3, 9, 0, "20990101"), (4, 10, 0, "99990101")):
        conn.execute("INSERT INTO st_articles (statute_id, article_no_num, article_branch, title, article_text, "
                     "article_eff_date) VALUES (?, ?, ?, '제목', '본문', ?)", (sid, num, branch, eff))
    meta = {"id": 2, "law_id": "L", "name": "시험법", "kind": "법률"}
    resp = _detail_statute_at_date(conn, meta, [(8, 2), (9, None), (10, None)], "20150101", asked_iso="20150101")
    assert resp["added"] == {"8-2": "20180101"} and set(resp["pending"]) == {"9", "10"}
    out = _format_response_md({"status": "ok", **resp})
    assert "- 제8조의2(2018-01-01 시행 법령부터): 2015-01-01 시점에는 아직 없던 번호" in out
    assert "- 제9조(2099-01-01 시행 예정): 2015-01-01 시점에는 시행 전인 조문" in out
    assert "- 제10조: 시행일이 정해지지 않은 개정 법령에만 있는 번호입니다" in out and "9999" not in out


def test_an_unreadable_case_number_is_named():
    out = call("precedent_search", case_number="2016두")
    assert "case_number '2016두' 에서 사건번호를 읽지 못했습니다" in out and "인자에 넣으세요" not in out
    assert "case_number '2016두' 에서 사건번호를 읽지 못했습니다(예: 2010다89012) — 빼고 query 로만 찾았습니다" in call(
        "precedent_search", query="사기 편취", case_number="2016두")


def test_point_in_time_outline_lists_unamended_articles():
    def numbers(out):
        return {n for n in re.findall(r"^- (\d+):", out, re.M) if n != "0"}

    then = call("statute_read", statute_id=468, offense_date="2000.1.1")
    assert "- 2000-01-01 기준 문언입니다" in then and numbers(then) == numbers(call("statute_read", statute_id=468))


def test_sizes_read_from_a_case_text():
    from lawful_mcp.harness_local.tools._magnitude import amount_won, band, band_label, blood_alcohol, treatment_days

    # a part's total wins over its items; otherwise the amounts received are summed and a promise ("…원을 주면") is
    # not; a judgment's parts (" / ", one per count) are added
    assert amount_won("78회에 걸쳐 합계 869,330,000원 / 총 3,999만 원 상당") == 909_320_000
    assert amount_won("A로부터 1,000만 원을 받고, B로부터 2,000만 원을 받아 합계 금 3,000만 원을 편취") == 30_000_000
    assert amount_won("총 62억 1,600만 원을 교부받아 편취하였다. / 총 45억 600만 원을 교부받아 편취하였다.") == 10_722_000_000
    # money paid back and a prior record's fine are not money taken
    assert amount_won("피해금 1억 원을 편취하고, 그 중 5,000만 원을 돌려받았다") == 100_000_000
    assert amount_won("벌금 300만 원의 약식명령을 받고, 피해자로부터 200만 원을 받았다") == 2_000_000
    # 천·백 inside a group of 만
    assert amount_won("5천500만 원을 편취") == 55_000_000 and amount_won("2억 1천 4백만 원 상당") == 214_000_000
    assert blood_alcohol("혈중알코올농도 0. 129％") == 0.129 and treatment_days("전치 3주의 상해") == 21
    assert amount_won("5,000만 원을 주면 … 2,500만 원을 송금받고, 현금 2,000만 원을 지급받았다") == 45_000_000
    assert amount_won("1억여 원을 편취") == 100_000_000
    assert blood_alcohol("혈중알콜농도 0.082퍼센트") == 0.082 and blood_alcohol("술을 마셨다") is None
    assert treatment_days("약 2주간의 치료가 필요한") == 14 and treatment_days("6개월 이상의 치료가 필요한") == 180
    assert band_label("amount_won", band("amount_won", 35_000_000), band("amount_won", 35_000_000)) == "금액 1천만 원 이상 5천만 원 미만"
    assert band_label("treatment_days", 0, 0) == "치료 기간 14일 이하"
