"""statute_search and statute_read on the sample database: matched articles in the list, partial matches, one call to
articles, articles past the cap or joined in one string, arguments kept apart, version dates, addenda and repealed
laws."""

import os
import sqlite3

from lawful_mcp.harness_local.deps import HarnessDeps
from lawful_mcp.harness_local.tools import statutes


class Ctx:
    deps = HarnessDeps(dive_subagent=None)


def search(**args):
    return statutes.statute_search(Ctx(), **args)


def read(**args):
    return statutes.statute_read(Ctx(), **args)


def test_a_keyword_search_shows_the_article_it_matched():
    out = search(query="개인정보 보호법 주민등록번호")
    assert "## mode: list" in out and "검색어가 든 조문: 제24조의2(주민등록번호 처리의 제한)" in out


def test_without_an_article_holding_every_word_the_search_takes_the_most_and_says_so():
    out = search(query="근로기준법 해고예고 서면통지 사용자")
    assert "'해고예고'·'서면통지'·'사용자'가 모두 든 조문이 없어, 그중 2개가 함께 든 조문으로 찾았습니다" in out
    assert "검색어가 든 조문: 제27조(해고사유 등의 서면통지)" in out


def test_a_query_naming_one_statute_with_article_numbers_reaches_the_text():
    out = search(query="근로기준법 제26조")
    assert "## mode: detail" in out and "검색어에 적힌 「근로기준법」" in out and "제26조(해고의 예고)" in out
    both = search(query="근로기준법 제26조 제27조")
    assert "제26조(해고의 예고)" in both and "제27조(해고사유 등의 서면통지)" in both


def test_articles_past_the_eighth_in_a_query_are_named():
    out = search(query="민법 " + " ".join(f"제{n}조" for n in range(750, 761)))
    assert [line[4:7] for line in out.splitlines() if line.startswith("### ")] == [str(n) for n in range(750, 758)]
    assert ("검색어의 조문 11개 중 앞 8개만 조회했습니다(호출당 최대 8개). 나머지(758, 759, 760)는 "
            "statute_read(statute_id=584, articles=[…]) 로 부르세요.") in out


def test_articles_joined_in_one_string_are_all_read():
    joined = read(statute_id=34292, articles="185,188")
    assert "### 185 일반교통방해" in joined and "### 188 교통방해치사상" in joined
    assert joined == read(statute_id=34292, articles=["185", "188"])
    mixed = read(statute_id=34292, articles=["제185조, 제188조", "250"])
    assert all(f"### {n} " in mixed for n in (185, 188, 250))
    # A JSON list behind a stray '=' (seen in production) and quoted parts read as the same articles.
    assert read(statute_id=34292, articles='=["185", "188"]') == joined
    assert read(statute_id=34292, articles="'185','188'") == joined
    # Not every part an article (a paragraph): left as one token, as before.
    assert statutes._split_joined_articles(["750조 제1항, 제2항"]) == ["750조 제1항, 제2항"]
    assert statutes._split_joined_articles(["347의2, 부칙 3, 별표 5"]) == ["347의2", "부칙 3", "별표 5"]
    assert statutes._split_joined_articles(["1, 부칙 제3조의2"]) == ["1", "부칙 제3조의2"]
    assert statutes._split_joined_articles([",", " , "]) == [",", " , "]


def test_search_and_read_take_no_argument_of_the_other():
    from pydantic_ai.tools import Tool

    params = {f.__name__: set(Tool(f).function_schema.json_schema["properties"])
              for f in (statutes.statute_search, statutes.statute_read)}
    assert params == {"statute_search": {"query", "offense_date"},
                      "statute_read": {"statute_id", "articles", "offense_date"}}
    assert search() == ("## status: missing_input\n- message: query(법령명·낱말)가 필요합니다. 받은 statute_id 의 "
                        "본문은 statute_read 로 보세요.")
    assert read() == ("## status: missing_input\n- message: statute_search 가 준 statute_id 가 필요합니다. "
                      "법령을 모르면 statute_search 로 찾으세요.")
    named = read(statute_id="근로기준법", articles=["26"])
    assert named.startswith("## status: bad_statute_id") and "statute_search 로 다시 찾으세요" in named


def test_a_very_long_outline_comes_as_its_table_of_contents():
    toc = read(statute_id=584)
    assert "## articles" not in toc and len(toc) < 5000
    assert ("## 목차 — 조문 1193개는 목록이 길어 편·장·절과 조문 범위만 보입니다. 본문은 articles로(최대 8개), "
            "조문 찾기는 statute_search(query='민법 낱말')로 부르세요.\n- 제1편 총칙 (제1조~제184조)\n"
            "  - 제1장 통칙 (제1조~제2조)\n  - 제2장 인 (제3조~제30조)\n    - 제1절 능력 (제3조~제17조)\n"
            "    - 제2절 주소 (제18조~제21조)\n") in toc
    assert "\n  - 제7장 소멸시효 (제162조~제184조)\n" in toc and "\n      - 제5관 면제 (제506조)\n" in toc
    # Shorter outlines keep every article title; a law without 편 starts its contents at 장.
    assert "## articles (132)\n- 1: 목적\n" in read(statute_id=11189)


def test_many_branch_articles_come_as_a_list_and_a_few_in_full():
    many = read(statute_id=584, articles=["959"])
    assert "### 959 위임규정의 준용" in many and "### 959의2" not in many
    assert '## 제959조의 가지 조문 19개 — 많아서 제목과 본문 앞부분만 보입니다. 본문은 articles로 부르세요(예: ["959의2"])' in many
    assert "\n- 959의2: 한정후견의 개시 — 가정법원의 한정후견개시의 심판이 있는 경우에는 그 심판을 받은 사람의 한…\n" in many
    few = read(statute_id=11189, articles=["76"])
    assert "### 76의2" in few and "### 76의3" in few and "가지 조문" not in few


def test_a_current_lookup_states_the_version_its_text_is_from():
    assert "- 현행 문언입니다(" in read(statute_id=468, articles=["1"])
    assert "- 현행 조문 제목 목록입니다(" in read(statute_id=11189)
    dated = read(statute_id=468, articles=["1"], offense_date="2000-01-01")
    assert "- 2000-01-01 기준 문언입니다" in dated and "- 현행 문언입니다" not in dated


def test_a_repealed_law_in_the_list_is_marked_repealed_not_pointed_to_an_old_version():
    match = {"statute_id": 1, "law_id": "S", "name": "증권거래법", "is_repealed": True,
             "current": {"id": 2, "name": "증권거래법", "effective_date": "19620115", "renamed": False}}
    out = statutes._format_response_md({"status": "ok", "mode": "list", "matches": [match]})
    assert "폐지된 법령 — 뒤를 잇는 현행 법령이 없습니다" in out and "현행 아님" not in out


def test_addenda_are_looked_up_where_the_corpus_has_them():
    assert statutes._articles_in_query("민법 제390조 제482조의2") == ["390", "482의2"]
    assert statutes._articles_in_query("어떤 법 부칙 제51조") == ["부칙 51"]
    assert statutes._addenda_specs(["부칙", "부칙 제3조의2", "13"]) == [(None, None), (3, 2)]
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.executescript("""
        CREATE TABLE st_addenda (law_id TEXT, promul_date TEXT, promul_no TEXT, article_no INTEGER,
                                 article_branch INTEGER, title TEXT, article_text TEXT);
        INSERT INTO st_addenda VALUES ('L', '20100101', '100', 1, 0, '시행일', '제1조(시행일) 공포한 날부터 시행한다.'),
            ('L', '20100101', '100', 2, 0, '경과조치', '제2조(경과조치) 종전의 규정에 따른다.'),
            ('L', '20200101', '200', 2, 0, '적용례', '제2조(적용례) 이 법 시행 후부터 적용한다.');
    """)
    listed = statutes._addenda(conn, "L", [(None, None)], "20261103")
    assert [g["date"] for g in listed["addenda_list"]] == ["20200101", "20100101"]
    old = statutes._addenda(conn, "L", [(2, None)], "20150101")["addenda"]
    assert [a["label"] for a in old] == ["제2조(경과조치)"]
    assert "이 DB에 없습니다" in statutes._addenda(conn, "X", [(2, None)], "20261103")["addenda_note"]
    # lawful-mcp: the bundled sample ships its laws' addenda (the research sample has none), so the list comes
    # back; '부칙' is still not called an excluded unit.
    out = read(statute_id=468, articles=["1", "부칙"])
    assert "## 부칙 목록" in out and "본문이 오지 않습니다" not in out
    mixed = read(statute_id=468, articles=["1", "별표1"])
    assert "별표1: 조문이 아니라 본문이 오지 않습니다(본문은 이 DB에 없습니다)." in mixed
    assert "거기 없으면 그 별표만 따로 부르세요(예: articles=['별표 5'])." in mixed
    # No hint says there is no annexed table: the API reads an annexed table's file address with web_fetch.
    assert read(statute_id=468, articles=["별표 9"]) == (
        "## status: bad_articles\n- message: 요청한 번호의 별표가 이 법령의 별표 목록에 없습니다 — statute_id 만 넣으면 "
        "별표 목록(제목과 파일 주소)이 함께 옵니다.\n- statute_id: 468\n- articles: ['별표 9']")


def test_article_version_queries_start_from_the_laws_versions():
    """The per-article version queries walk the law's versions, not the article number across every law. Built from
    the sample database's own table and index definitions but without its ANALYZE statistics, as the production
    corpus has none: the planner then started from the article-number index (article 1: 28,307 rows of 1.67M), and a
    search inside a statute ran that for every article of the law."""
    sample = sqlite3.connect(f"file:{os.environ['HARNESS_DB']}?mode=ro", uri=True)
    ddl = [r[0] for r in sample.execute(
        "SELECT sql FROM sqlite_master WHERE tbl_name IN ('st_statutes', 'st_articles') AND sql IS NOT NULL "
        "AND type IN ('table', 'index') ORDER BY type DESC")]
    sample.close()
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    for sql in ddl:
        conn.execute(sql)
    cols = [r[1] for r in conn.execute("PRAGMA table_info(st_statutes)")]
    for sid, law_id, eff in ((1, "L", "20200101"), (2, "L", "20210101"), (3, "M", "20200101"), (4, "L", "29990101")):
        row = {c: None for c in cols} | {"id": sid, "law_id": law_id, "name": law_id, "effective_date": eff}
        conn.execute(f"INSERT INTO st_statutes ({', '.join(row)}) VALUES ({', '.join('?' * len(row))})", list(row.values()))
        conn.execute("INSERT INTO st_articles (statute_id, article_no, article_no_num, article_branch, title, article_text,"
                     " article_eff_date) VALUES (?, '3', 3, 0, ?, ?, ?)", (sid, f"제목{sid}", f"제3조 글{sid}", eff))
    seen: list[str] = []
    conn.set_trace_callback(seen.append)
    assert statutes._get_historic_article(conn, "L", 3, 0, "20250101")["article_text"] == "제3조 글2"
    assert statutes._pending_article(conn, "L", "20250101", 3, 0)["effective_date"] == "29990101"
    assert statutes._added_article(conn, "L", "20200601", 3, None) == "20210101"
    conn.set_trace_callback(None)
    plans = [[r[3] for r in conn.execute("EXPLAIN QUERY PLAN " + q)] for q in seen if "st_articles" in q]
    assert len(plans) == 3
    for plan in plans:
        assert plan[0].startswith("SEARCH s ") and "idx_st_articles_no" not in " ".join(plan), plan


def test_a_common_name_written_as_one_word_of_the_query_is_read_as_its_statute():
    # `statute_aliases` was read only when the whole query was the common name: '헌법 제10조' listed ten other rules.
    out = search(query="헌법 제10조")
    assert "## mode: detail" in out and "검색어에 적힌 「대한민국헌법」" in out and "\n### 10 " in out
    assert "검색어에 적힌 「특정범죄 가중처벌 등에 관한 법률」" in search(query="특가법 제5조의3")
    assert search(query="헌법").splitlines()[3].startswith("- statute_id=468 · 대한민국헌법")   # alone, as before


def test_article_numbers_the_search_did_not_read_are_said():
    not_read = "검색어의 조문 번호는 읽지 않았습니다 — 검색어에 적힌 이름으로 법령 하나가 정해질 때만 읽습니다"
    assert not_read in search(query="범죄수익은닉의 규제 및 처벌에 관한 법률 제3조")   # the name lacks its '등'
    assert not_read in search(query="제750조")                                          # no statute named
    assert not_read not in search(query="민법 제750조") and not_read not in search(query="민법 불법행위")


def test_a_named_statute_with_no_version_on_the_date_is_said_to_be_missing_from_the_list():
    out = search(query="근로기준법 제23조", offense_date="1950.1.1")
    assert ("검색어에 적힌 「근로기준법」은 이 DB에 1950-01-01 에 시행 중이던 문언이 없어 목록에 없습니다"
            "(가장 이른 것 1953-08-09 시행). offense_date 없이 찾으면 목록에 나옵니다.") in out
    assert "조문 번호는 읽지 않았습니다" not in out   # one reason, the date
    assert "- statute_id=11189 · 근로기준법" in search(query="근로기준법")
    assert "시행 중이던 문언이 없어" not in search(query="근로기준법 제23조", offense_date="2020.1.1")


def test_an_empty_list_says_so_in_one_line():
    for query in ("없는낱말이다 없는말이에요", "없는낱말이다", "!!!"):
        out = search(query=query)
        assert out.splitlines()[2:] == ["- message: 맞는 법령이 없습니다 — 법령 이름을 정확히 쓰거나 조문에 나올 다른 "
                                        "낱말(세 글자 이상)로 다시 찾으세요.", "## matches (0)"], query
    assert "맞는 법령이 없습니다" not in search(query="절도")   # short words have their own line


def test_numbers_alone_beside_a_statute_name_are_its_articles():
    for query in ("형법 347의2", "형법 347-2"):
        assert "### 347의2 컴퓨터등 사용사기" in search(query=query), query
    # in a row, however joined: spaces, a comma, a middle dot (U+00B7, and U+318D the tokenizer takes for a letter),
    # a slash, brackets, a closing period
    for query in ("민법 750 751", "민법 750, 751", "민법 750,751", "민법 750·751", "민법 750ㆍ751", "민법 750/751",
                  "민법 (750) 751."):
        out = search(query=query)
        assert "### 750 불법행위의 내용" in out and "### 751 " in out, query
    assert "## mode: list" in search(query="민법 불법행위 750")   # among other words a number stays a word
    # '347-2' is one number, not 347 and 2; a decimal, a year, a date and an amount are no article numbers
    assert "### 2 " not in search(query="형법 347-2")
    for query in ("형법 0.03", "형법 2020", "민법 2019. 7. 16.", "민법 6,000", "민법 1일 3/10,000"):
        out = search(query=query)
        assert "## mode: list" in out and "없는 조문" not in out, query


def test_an_article_number_inside_a_statute_name_is_part_of_the_name():
    name = "이자제한법 제2조제1항의 최고이자율에 관한 규정"
    assert statutes._articles_in_query(name, {name.replace(" ", "")}) == []
    assert statutes._articles_in_query(name + " 제1조", {name.replace(" ", "")}) == ["1"]
    assert statutes._articles_in_query("이자제한법 제2조", {"이자제한법"}) == ["2"]


def test_a_dated_list_says_its_administrative_rules_are_current():
    # Administrative rules are searched in their current edition whatever the date; the list did not say so.
    note = "목록의 행정규칙은 현행 문언입니다 — offense_date 는 쓰지 않았습니다."
    assert note in search(query="소득공제 신용카드", offense_date="2020.1.1")
    assert note not in search(query="소득공제 신용카드")                   # no date
    assert note not in search(query="손해배상", offense_date="2020.1.1")   # no administrative rule in the list


def test_of_the_laws_that_have_held_a_name_the_one_called_so_now_is_the_named_law():
    # 해상교통안전법: the former name of one law (now 해사안전기본법) and the name of another, both in the list
    held = [{"law_id": "014483", "statute_id": 5231, "name": "해상교통안전법", "name_in_query": 7},
            {"law_id": "000058", "statute_id": 29, "name": "해사안전기본법", "name_in_query": 7}]
    assert statutes._named_law(held, {"해상교통안전법", "교통안전법"}) is held[0]
    assert statutes._named_law(held[1:], {"해상교통안전법"}) is held[1]   # the one law that held it: as before
    # both called so, or neither: no single law, and the list answers
    assert statutes._named_law([dict(m, name="해상교통안전법") for m in held], {"해상교통안전법"}) is None
    assert statutes._named_law([dict(m, name="해사안전기본법") for m in held], {"해상교통안전법"}) is None


def test_a_named_statute_is_read_for_the_short_words_the_index_left_out():
    # The index holds words of three characters and more: '회수' was left out unsaid and 제10조의7 shown.
    out = search(query="상가건물 임대차보호법 권리금 회수")
    assert "「상가건물 임대차보호법」에서 낱말('권리금'·'회수')이 모두 든 조문 1개: 제10조의4(권리금 회수기회 보호 등)" in out
    assert "검색어가 든 조문: 제10조의4(권리금 회수기회 보호 등)" in out
    # no article holds both words: the article holding the longer one, which the index showed, stays first
    out = search(query="형법 컴퓨터등 미수")
    assert "그중 1개가 든 조문 40개를 보입니다: 제347조의2(컴퓨터등 사용사기)" in out
    assert "검색어가 든 조문: 제347조의2(컴퓨터등 사용사기)" in out
    # the article holding the most words lacks the longer word the index's article holds: that one stands, and the
    # words the index left out are named
    out = search(query="형법 컴퓨터등 미수 처벌")
    assert ("'미수'·'처벌': 두 글자 이하 낱말은 본문 검색에서 빠졌습니다 — 「형법」의 '검색어가 든 조문'은 나머지 낱말로 "
            "고른 것입니다.") in out and "검색어가 든 조문: 제347조의2(컴퓨터등 사용사기)" in out
    assert "- message:" not in search(query="개인정보 보호법 주민등록번호")   # every word is in the index: as before
