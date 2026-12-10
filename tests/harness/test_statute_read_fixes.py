"""statute_read on the sample database: a past version read by its id, administrative rules and dates, identifiers
that are not found or unreadable, labels of unnumbered bodies and annexed tables, and the table of contents.
The sample holds each law's articles in one version only and no annexed tables, so the tests that need them run on a
copy with a few rows added (`past_db`)."""

import os
import re
import shutil
import sqlite3

import pytest

from lawful_mcp.harness_local.deps import HarnessDeps, open_db
from lawful_mcp.harness_local.tools import statutes

OLD_347 = ("제347조 (사기) ①사람을 기망하여 재물의 교부를 받거나 재산상의 이익을 취득한 자는 10년이하의 징역 또는 "
           "2천만원이하의 벌금에 처한다.")


class Ctx:
    deps = HarnessDeps(dive_subagent=None)


def read(**args):
    return statutes.statute_read(Ctx(), **args)


def search(**args):
    return statutes.statute_search(Ctx(), **args)


@pytest.fixture(scope="module")
def past_copy(tmp_path_factory):
    path = tmp_path_factory.mktemp("statute_read") / "sample_with_past_rows.db"
    shutil.copy(os.environ["HARNESS_DB"], path)
    conn = sqlite3.connect(path)
    # 형법 as in force from 2013-06-19 (id 30929): §347 with the fine of that time
    conn.execute("INSERT INTO st_articles (statute_id, article_no, article_no_num, article_branch, title, article_text, "
                 "article_eff_date) VALUES (30929, '347', 347, 0, '사기', ?, '20130619')", (OLD_347,))
    # 민법 (law_id 001706) with 27 annexed tables, the first without a number (stored as 0)
    # lawful-mcp: the bundled sample's annexed-table index has no raw-number column (`byl_no`); the tool reads
    # the parsed number.
    conn.executemany("INSERT INTO st_byeolpyo (scope, owner_id, kind, byl_no_num, byl_branch, title, file_url) "
                     "VALUES ('law', '001706', '별표', ?, 0, ?, ?)",
                     [(n, f"표 {n}", f"https://example.invalid/{n}.hwp") for n in range(27)])
    # lawful-mcp: the bundled sample ships 형법's addenda, promulgated before the 2013 version and after it, so
    # none is added. It holds no amendment after a law's current whole text (in the research sample 형법 30946
    # after 578), so one is: 형법 from 2026-11-01, with no article of its own.
    conn.execute("INSERT INTO st_statutes (id, law_id, name, kind, effective_date, change_kind) "
                 "VALUES (99946, '001692', '형법', '법률', '20261101', '일부개정')")
    conn.commit()
    conn.close()
    return path


@pytest.fixture
def past_db(past_copy, monkeypatch):
    monkeypatch.setenv("HARNESS_DB", str(past_copy))
    return past_copy


def test_a_past_version_read_by_its_id_gives_its_own_wording_and_names_the_current_version(past_db):
    # 30929 = 형법 in force from 2013-06-19 (a dated search hands out this id); 578 = the sample's current version.
    line = "- 현행 아님 — 2013-06-19 시행 법령의 문언입니다. 이 법의 현행은 2026-10-02 시행 법령, statute_id=34292 입니다."
    old = read(statute_id=30929, articles=["347"])
    assert line in old and "현행 문언입니다" not in old and OLD_347 in old
    assert "- 문언: 2013-06-19 시행 법령에 실린 것" in old
    dated = read(statute_id=30929, articles=["347"], offense_date="2013-06-19")
    assert "- 2013-06-19 기준 문언입니다 — 현행은 2026-10-02 시행 법령." in dated
    assert [x for x in old.splitlines() if x != line] == [x for x in dated.splitlines() if "기준 문언입니다" not in x]
    # the current version's id still reads today's wording, and so does a past id read for another tool's response
    now = read(statute_id=34292, articles=["347"])
    assert "- 현행 문언입니다" in now and "5천만원 이하의 벌금" in now and "현행 아님" not in now
    conn = open_db()
    try:
        embedded = "\n".join(body for _, body in statutes.article_sections(conn, 30929, [(347, 0)], None))
    finally:
        conn.close()
    assert "- 현행 문언입니다" in embedded and "5천만원 이하의 벌금" in embedded and OLD_347 not in embedded


def test_a_past_version_s_outline_and_missing_articles_speak_of_its_date(past_db):
    outline = read(statute_id=30929)
    assert ("- 현행 아님 — 2013-06-19 시행 법령의 조문 제목 목록입니다. 이 법의 현행은 2026-10-02 시행 법령, "
            "statute_id=34292 입니다.") in outline
    assert outline.split("## articles")[1] == " (1)\n- 347: 사기"
    # 제250조 is in the sample from the current version only: at the 2013 version it reads as a number added later,
    # and today's wording is asked at the current version's id (the past id with no date gives the past wording)
    later = read(statute_id=30929, articles=["250"])
    assert "2013-06-19 시점에는 아직 없던 번호입니다" in later
    assert "그 시점의 번호는 statute_id 만 넣어 조문 제목 목록을 받아 확인하고" in later
    assert "지금 문언이 필요하면 현행 statute_id=34292 로 조회하세요." in later
    dated_past_id = read(statute_id=30929, articles=["250"], offense_date="2013-06-19")
    assert "같은 offense_date 로 조문 제목 목록을 받아 확인하고, 지금 문언이 필요하면 현행 statute_id=34292 로" in dated_past_id
    dated = read(statute_id=34292, articles=["250"], offense_date="2013-06-19")
    assert "같은 offense_date 로 조문 제목 목록을 받아 확인하고, 지금 문언이 필요하면 offense_date 없이 조회하세요." in dated


def test_a_past_version_s_addenda_alone_are_marked_and_end_at_its_date(past_db):
    # read with no article, the past id gave today's addenda list under a header that named no version
    line = "- 현행 아님 — 2013-06-19 시행 법령의 문언입니다. 이 법의 현행은 2026-10-02 시행 법령, statute_id=34292 입니다."
    old, now = read(statute_id=30929, articles=["부칙"]), read(statute_id=34292, articles=["부칙"])
    assert line in old and "## 부칙 목록 (2013-06-19까지 공포된 것, " in old
    dates = re.findall(r"(?m)^- (\d{4}-\d{2}-\d{2}) 공포 ", old)
    assert dates and max(dates) <= "2013-06-19" < max(re.findall(r"(?m)^- (\d{4}-\d{2}-\d{2}) 공포 ", now))
    assert "현행 아님" not in now and "까지 공포된 것" not in now and "## 부칙 목록 (" in now
    # a date asked cuts the list the same way, and its heading says so
    assert "## 부칙 목록 (2013-06-19까지 공포된 것, " in read(statute_id=34292, articles=["부칙"], offense_date="2013.6.19")


def test_a_version_after_the_current_one_and_a_repealed_law_read_as_before(past_db):
    # lawful-mcp: 99946 = the amendment `past_copy` adds after the current whole text (34292): today's wording, as
    # with 34292
    assert read(statute_id=99946, articles=["347"]).replace("99946", "34292") == read(statute_id=34292, articles=["347"])


def test_an_administrative_rule_read_with_a_date_says_the_date_picked_nothing():
    line = "- 행정규칙은 offense_date 로 문언을 고르지 않습니다 — 이 statute_id 는 2026-09-22 시행 행정규칙입니다."
    plain = read(statute_id="admrul-22408", articles=["1"])
    dated = read(statute_id="admrul-22408", articles=["1"], offense_date="2010-01-06")
    assert line not in plain and [x for x in dated.splitlines() if x != line] == plain.splitlines()
    assert dated.splitlines()[4] == line                      # under the header and its url
    assert line in read(statute_id="admrul-22408", offense_date="2010-01-06")           # the outline too
    assert "offense_date 로 문언을 고르지" not in read(statute_id=34292, articles=["347"], offense_date="2020-01-06")


def test_a_statute_id_the_db_does_not_hold_says_what_to_do():
    hint = ("- message: 이 statute_id 의 문서가 이 DB에 없습니다 — statute_search 가 준 statute_id 를 글자 그대로 넣거나, "
            "statute_search 로 다시 찾으세요.")
    for sid in (999999, "admrul-999999", "trty-999999"):
        out = read(statute_id=sid)
        assert out.startswith("## status: not_found\n") and hint in out.splitlines()


def test_the_unreadable_id_message_names_the_three_forms_the_description_names():
    out = read(statute_id="근로기준법")
    assert "법령은 정수(예: 584), 행정규칙은 'admrul-18060', 조약은 'trty-1307' 형태입니다" in out
    assert all(form in statutes.statute_read.__doc__ for form in ("584", "'admrul-18060'", "'trty-1307'"))


def test_an_empty_article_list_reads_as_no_articles_given():
    assert read(statute_id=34292, articles=[]) == read(statute_id=34292)


def test_the_description_says_when_branch_articles_come_as_titles():
    assert statutes.BRANCHES_IN_FULL == 3      # four or more are listed with their titles (`_detail_statute`)
    assert "가지 조문이 넷 이상이면 제목과 본문 앞부분만" in statutes.statute_read.__doc__


def test_text_stored_as_article_0_is_not_called_article_0():
    assert statutes._article_label(0, 0) == "조문 번호 없는 글"
    assert statutes._article_label(58, 2) == "제58조의2"
    assert "유구한 역사와 전통" in read(statute_id=468, articles=["0"])      # it is read the way the label says


def test_a_missing_article_of_a_rule_or_a_treaty_is_not_said_of_statute_history():
    rule = read(statute_id="admrul-22408", articles=["99"])
    assert "- 이 행정규칙에 이 번호의 조문이 없습니다." in rule and "연혁법령" not in rule
    treaty = statutes._missing_lines({"missing": ["999"], "statute": {"treaty_id": 1307}})
    assert "- 이 조약에 이 번호의 조문이 없습니다." in treaty and "연혁법령" not in "\n".join(treaty)
    assert "- 현행법령·연혁법령 어디에도 이 번호의 조문이 없습니다." in read(statute_id=34292, articles=["9999"])


def test_annexed_tables_without_a_number_past_the_first_25_and_under_a_date(past_db):
    head = "## 별표 (27) — 앞 25건만(나머지는 articles=['별표 N'] 으로)"
    out = read(statute_id=584)
    assert f"{head} · 본문은 이 DB에 없습니다.\n- 별표 표 0\n" in out and "별표 0" not in out
    assert "- 별표 24 표 24" in out and "별표 25 표 25" not in out
    assert "별표 26 표 26" in read(statute_id=584, articles=["별표 26"])         # the rest come by number
    # the index holds one list per law: under a date the list is still that one, and says so
    assert f"{head} · 날짜로 고르지 않은 목록 · 본문은 이 DB에 없습니다." in read(statute_id=584, offense_date="2026-06-01")
