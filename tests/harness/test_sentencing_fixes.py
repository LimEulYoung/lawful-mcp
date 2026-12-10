"""Sentencing statistics: groups by the charges a judgment holds, convictions only, real severity order, provision
groups, last ten years, old spellings, what each shown judgment noted; and the two tools — the search that names the
candidates with their ids, and the read that takes only those ids."""

import importlib
from dataclasses import replace
import json
import re
import sqlite3
from types import SimpleNamespace

# Modules, not the functions of the same name that lawful_mcp.harness_local.tools exports.
ss = importlib.import_module("lawful_mcp.harness_local.tools.sentence_statistics")
penalty = importlib.import_module("lawful_mcp.harness_local.tools.statutory_penalty")
statutes = importlib.import_module("lawful_mcp.harness_local.tools.statutes")
sa = importlib.import_module("lawful_mcp.harness_local.tools.sentencing_read")
se = importlib.import_module("lawful_mcp.harness_local.tools.sentencing_search")
ci = importlib.import_module("lawful_mcp.harness_local.tools._charge_index")
agents = importlib.import_module("lawful_mcp.harness_local.agents")

CTX = SimpleNamespace(deps=SimpleNamespace(exclude_case_ids=frozenset()))
ID = se.charge_id


def search(query):
    return se.sentencing_search(CTX, query)


def read(*charges, date=None, **sizes):
    """The sentencing data of official charge names, by their ids."""
    return sa.sentencing_read(CTX, [ID(c) for c in charges], date, **sizes)


def ids(out):
    """The candidates of a search result, in order."""
    return [se.charge_of(i) for i in re.findall(r"(?m)^- id: (\S+) · ", out)]


def row(case_id, kind, months=None, fine=None, probation=0, year=2020, defendant="A"):
    return {"case_id": case_id, "defendant_id": defendant, "sentence_type": kind, "sentence_months": months,
            "fine_amount": fine, "probation": probation, "probation_months": 24 if probation else None,
            "decision_year": year, "term_kind": None, "sentence_months_min": None,
            "case_number": f"2020고단{case_id}", "sentencing_reason": None}


def test_fines_sort_by_amount_not_year():
    rows = [row(1, "fine", fine=700_000, year=2025), row(2, "fine", fine=500_000, year=2017),
            row(3, "fine", fine=200_000, year=2013), row(4, "fine", fine=1_000_000, year=2010),
            row(5, "imprisonment", months=6, year=2012), row(6, "imprisonment", months=6, probation=1, year=2011)]
    ordered = [r["case_id"] for _q, r in ss._stratified_sample(rows)]
    assert ordered == [3, 2, 1, 4, 6, 5]  # suspended before executed of the same length


def test_one_judgment_once_in_comparables():
    rows = [row(i, "fine", fine=100_000 * i) for i in range(1, 30)]
    rows += [row(99, "imprisonment", months=12, defendant=d) for d in "ABCD"]
    sample = ss._stratified_sample(rows)
    assert len({r["case_id"] for _q, r in sample}) == len(sample)


def test_medians_are_observed_values():
    rows = [row(i, "fine", fine=f) for i, f in enumerate([300_000, 500_000, 1_000_000, 2_000_000, 9_000_000])]
    assert ss._medians(rows) == ["벌금 중앙값 1,000,000원 (가운데 50% 500,000~2,000,000원)"]


def test_old_spellings_are_named_beside_the_pool():
    from lawful_mcp.harness_local.deps import open_db

    conn = open_db()
    try:
        index = ss.official_index(conn)
        assert "폭력행위등처벌에관한법률위반(집단·흉기등상해)" in ss._former_names(index, "특수상해")
        assert "교통사고처리특례법위반" in ss._umbrella_names(conn, index, "교통사고처리특례법위반(치상)")
        assert "특정범죄가중처벌등에관한법률위반(도주차량)" in ss._umbrella_names(
            conn, index, "특정범죄가중처벌등에관한법률위반(도주치상)")
        assert ss._umbrella_names(conn, index, "사기") == []
    finally:
        conn.close()


def test_shown_cases_carry_what_their_judgment_noted():
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("CREATE TABLE prec_sentences (case_id INTEGER PRIMARY KEY, raw_v2 TEXT)")
    shown = [{**row(1, "imprisonment", months=12), "case_number": "2020고단1", "sentencing_reason": "요약"},
             {**row(2, "fine", fine=500_000), "case_number": "2020고정2", "sentencing_reason": "요약"}]
    assert ss._noted(conn, shown) == {}  # no v2 data
    v2 = {"defendants": [{"id": "A", "prior_same": "예", "repeat_or_probation": "없음", "settlement": "아니오",
                          "restitution": "없음", "confession": "아니오", "magnitude": "편취액 합계 4,800만 원",
                          "guideline": {"type": "일반사기 > 제1유형(1억 원 미만)", "zone": "기본영역",
                                        "range": "6월 - 1년 6월", "factors": ""}}]}
    conn.execute("INSERT INTO prec_sentences VALUES (1, ?)", (json.dumps(v2, ensure_ascii=False),))
    noted = ss._noted(conn, shown)
    # Unmentioned circumstances are left out rather than written as 없음.
    assert noted == {(1, "A"): ["  사정: 동종 전과 있음 · 합의·처벌불원 없음 · 부인 · 피해·위험 「편취액 합계 4,800만 원」",
                                "  판결의 양형기준: 기본영역 · 6월 - 1년 6월 · 일반사기 > 제1유형(1억 원 미만)"]}
    lines = ss._case_lines(shown[0], noted[(1, "A")], frozenset({"공갈", "협박"}))
    assert lines[2:] == ["  다른 죄: 공갈 · 협박", "  선고: 징역 12월", *noted[(1, "A")]]  # no reason line
    assert ss._case_lines(shown[1])[-1] == "  양형 이유: 요약"


def grouped(monkeypatch, pool, names, **kw):
    """`_actual_sentences` over a made-up pool of (row, charges)."""
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE prec_sentences (case_id INTEGER PRIMARY KEY, raw_v2 TEXT)")
    monkeypatch.setattr(ss, "_fetch_pool", lambda _c, _n, _e: [(r, frozenset(c)) for r, c in pool])
    status, sections = ss._actual_sentences(conn, names, exclude=frozenset(), reference_year=None, **kw)
    return status, [line for heading, lines in sections for line in (heading, *lines)]


def test_statistics_take_the_groups_holding_every_charge_nearest_first(monkeypatch):
    pool = ([(row(i, "fine", fine=3_000_000), {"음주운전", "무면허운전"}) for i in range(10)]
            + [(row(100 + i, "imprisonment", months=12), {"음주운전", "무면허운전", "도주"}) for i in range(25)]
            + [(row(200 + i, "imprisonment", months=30), {"음주운전", "무면허운전", "도주", "상해"}) for i in range(9)]
            + [(row(300 + i, "fine", fine=1_000_000), {"음주운전"}) for i in range(100)]
            + [(row(400, "not_guilty"), {"음주운전", "무면허운전"})])
    status, lines = grouped(monkeypatch, pool, ["음주운전", "무면허운전"])
    text = "\n".join(lines)
    assert status == "ok"
    assert "- 이 죄들만: 유죄 10건 · 벌금 10 (100%) · 벌금 중앙값 3,000,000원 · 무죄 1건" in text
    assert "- 이 죄들 + 다른 죄 1개: 유죄 25건" in text and "- 음주운전만: 유죄 100건" in text
    # 10 + 25 reach 30; the third group and the single-charge judgments stay out of the statistics.
    assert "## 통계 표본 — 이 죄들만 ~ 이 죄들 + 다른 죄 1개" in text and "- 유죄 35건 · 무죄 1건" in text
    assert "- 형종: 징역 25 (71%) · 벌금 10 (29%)" in text
    assert "다른 죄: 도주" in text and "다른 죄: 상해" not in text


def test_fewer_than_thirty_convictions_are_listed_not_counted(monkeypatch):
    pool = ([(row(i, "imprisonment", months=6 + i), {"사기", "폭행"}) for i in range(3)]
            + [(row(10, "imprisonment", months=40), {"사기", "폭행", "공갈"})]
            + [(row(20 + i, "imprisonment", months=12), {"사기"}) for i in range(50)])
    status, lines = grouped(monkeypatch, pool, ["사기", "폭행"])
    text = "\n".join(lines)
    assert status == "low_n_grid" and "## 사례 나열" in text and "## 비교 판례" not in text
    assert "참고: 유죄 표본이 4건(30건 미만)이라" in text and text.count("- 사건:") == 4
    assert text.index("다른 죄: 공갈") > text.rindex("- 사건:") - 200  # the nearer group is listed first
    assert "- 사기만: 유죄 50건" in text and "- 폭행만: 유죄 0건" in text


def test_statistics_answer_for_several_charges_on_the_sample():
    one = read("사기")
    assert one.startswith("## status: ok") and "- 이 죄만: 유죄" in one and "## 통계 표본 — 이 죄만" in one
    assert "sentence: 무죄" not in one and "mean=" not in one and "- 최근 10년(2017~)" in one
    assert "## 관련 죄명" not in one   # the other charges an act may be are the search's to show
    two = read("사기", "폭행")
    assert "- 사기만: 유죄" in two and "- 폭행만: 유죄" in two
    assert "## 죄 조합별 (1심) — 입력한 죄: 사기, 폭행" in two


def test_each_provision_is_read_once_per_guideline():
    # 아동학대처벌법 §7 aggravates the crime it is committed with, so the name is mapped under the guideline of each
    # such crime (here 손괴 and 주거침입): one article, two categories — one provision each, never the same twice.
    from lawful_mcp.harness_local.deps import open_db

    with open_db() as conn:
        reading = penalty.read_charge(conn, "아동학대범죄의처벌등에관한특례법위반(신고의무자의아동학대)")
    assert reading.kind == "ok" and len(reading.provisions) == len(set(reading.provisions))
    assert len({p.article for p in reading.provisions}) == 1 and len({p.category_id for p in reading.provisions}) == 2
    assert all(p.penalty is not None for p in reading.provisions)
    # a provision that only aggravates another crime has no penalty of its own, and says so
    with open_db() as conn:
        alone = penalty.read_charge(conn, "아동·청소년의성보호에관한법률위반(신고의무자성범죄)")
    assert [p.penalty for p in alone.provisions] == [None] and "자기 법정형이 없는 가중 규정이다" in alone.provisions[0].reason


def test_the_search_says_how_it_read_the_name():
    # 일치 · 별칭 · a statute's charges · look-alike names only — one status would make a look-alike read as found
    exact = search("사기")
    assert exact.startswith("## status: ok") and "\n- 검색어 풀이: 일치 — 「사기」\n" in exact and ids(exact)[0] == "사기"
    alias = search("사기죄")
    assert "\n- 검색어 풀이: 별칭: 「사기죄」 → 「사기」\n" in alias and ids(alias)[0] == "사기"
    assert "조문 표기는 빼고 찾았다" in search("사기(형법 제347조)") and ids(search("사기(형법 제347조)"))[0] == "사기"
    like = search("직무집행방해")
    assert like.startswith("## status: ok") and "- 검색어 풀이: 글자가 비슷한 이름일 뿐" in like
    assert ids(like)[0] == "공무집행방해" and len(ids(like)) <= 8 and "## 근거 조문" not in like
    # a bare statute name: its charges that have a guideline or judgments, the bare name (other provisions) last
    bare = search("도로교통법위반")
    assert "- 검색어 풀이: 죄명 목록(도로교통법) — 「도로교통법위반」: 괄호 없는 표기" in bare and "## 근거 조문" not in bare
    assert ids(bare)[0] == "도로교통법위반(음주운전)" and ids(bare)[-1] == "도로교통법위반"
    assert re.search(r"(?m)^그 밖 \d+개는 뺐다", bare)
    for nothing in ("", " ", None):
        assert search(nothing).startswith("## status: missing_input")
    for no_name in ("347", "형법 제347조", "0, 1"):
        assert search(no_name).startswith("## status: not_found") and "죄명을 넣는다" in search(no_name)
    several = search("사기, 폭행")
    assert several.startswith("## status: not_found") and "죄마다 따로 찾는다" in several and "- id:" not in several
    assert search(["사기", "폭행"]) == several and ids(search(["사기"]))[0] == "사기"   # a list is folded, not a schema error
    assert search("없는죄명이다").startswith("## status: not_found")


def test_the_search_names_what_the_same_act_may_be_with_the_articles_text():
    # 12/8: agents called traffic injuries 업무상과실치상 (형법 §268) and a line under the data naming 교특(치상) was
    # mostly ignored. The search lists the special-law charges that take the name's article as their source crime —
    # both ways — and the charge's other forms in the Criminal Act, with every article's text whole: 특경법 §3's
    # 「5억원 이상」 comes 342 letters into the article.
    out = search("업무상과실치상")
    # lawful-mcp: the bundled sample holds 교특(치상) judgments (the research sample none), so it is not last and
    # its line carries a count.
    assert ids(out)[0] == "업무상과실치상" and set(ids(out)[1:]) == {
        "특정범죄가중처벌등에관한법률위반(도주치상)", "교통사고처리특례법위반(치상)"}
    assert "특별법 죄는 그 조문의 요건이 사실관계에 해당할 때만 적용되고" in out
    assert f"\n- id: {ID('업무상과실치상')} · 형법 §268 · 양형기준 과실치사상" in out
    assert f"\n- id: {ID('교통사고처리특례법위반(치상)')} · 교통사고처리특례법 §3 ① · 양형기준 교통범죄 · 1심 " in out
    for article in ("### §268 ", "### §3 ", "### §5의3 "):
        assert out.count(article) == 1, article
    back = search("교통사고처리특례법위반(치상)")
    assert ids(back)[0] == "교통사고처리특례법위반(치상)" and "업무상과실치상" in ids(back)
    special = search("특정경제범죄가중처벌등에관한법률위반(사기)")
    assert "사기" in ids(special) and "5억원 이상" in special and special.count("### §347의2 ") == 1
    assert "특정경제범죄가중처벌등에관한법률위반(사기)" in ids(search("사기"))
    assert {"특수상해", "상습상해", "폭력행위등처벌에관한법률위반(공동상해)"} <= set(ids(search("상해")))
    alone = search("공무집행방해")   # no special law takes it: nothing to tell apart, but its 특수 form is named
    assert "특별법 죄는" not in alone and "특수공무집행방해" in ids(alone)


def test_the_articles_version_line_says_which_wording_and_no_more():
    # 12/8 review: under the search, which takes no date, the version line ended 「행위 시점의 문언은 offense_date 로
    # 조회하세요」 — a call that is a schema error there, and two in a row end the run. 12/10: the line's second half is
    # dropped in every tool; how a date is given is in the tool descriptions (`offense_date`).
    for query in ("사기", "업무상과실치상", "형법위반(상해)", "도로교통법위반", "사기죄의방조", "없는죄명"):
        assert "offense_date" not in search(query), query
    assert "## 근거 조문 — 형법\n- 현행 문언입니다(" in search("사기")
    for out in (search("사기"), read("사기")):
        assert "시행 개정까지 반영).\n" in out and "행위 시점의 문언은" not in out


def test_accomplices_old_names_and_bare_statute_names_have_ids_of_their_own():
    # 12/8 review: names outside the charge table (「○○법위반」, 교사, 방조) are 27.5% of the judgments' charge rows
    aid = search("사기방조")
    assert ids(aid)[0] == "사기방조" and "특정경제범죄가중처벌등에관한법률위반(사기)방조" in ids(aid) and "사기" not in ids(aid)
    assert "## 죄 조합별 (1심) — 입력한 죄: 사기방조\n" in read("사기방조")
    assert "죄명의 '교사': 아래 법정형은 정범의 형이다" in read("위증교사")
    bare = search("전자금융거래법위반")
    assert ids(bare) == ["전자금융거래법위반"] and read("전자금융거래법위반").startswith("## status: ok")
    old = search("폭력행위등처벌에관한법률위반(집단·흉기등상해)")
    assert "옛 죄명표 표기다 — 현행 죄명은 「특수상해」" in old
    assert ids(old) == ["폭력행위등처벌에관한법률위반(집단·흉기등상해)", "특수상해"]
    assert "'미수': 이 법률의 죄명에 붙지 않는다" in search("도로교통법위반(음주운전)미수")
    assert ids(search("도로교통법위반(음주운전)미수")) == ["도로교통법위반(음주운전)"]


def test_the_read_takes_only_the_ids_the_search_gave():
    assert ID("사기") == "사기#c91e" and se.charge_of("사기#c91e") == se.charge_of(" 사기#C91E ") == "사기"
    for made_up in ("사기", "사기#0000", "사기 #c91e"[:2] + "죄#c91e", "#c91e", "c-347", "사기#c91", ID("사기죄")):
        out = sa.sentencing_read(CTX, [made_up], "2020.1.1")
        assert out.startswith("## status: unknown_id") and f"- 읽지 못한 id: {made_up}\n" in out, made_up
    mixed = sa.sentencing_read(CTX, [ID("사기"), "폭행#0000", ID("상해")], "2020.1.1")
    assert mixed.startswith("## status: unknown_id") and "- 읽지 못한 id: 폭행#0000\n" in mixed and "## 죄:" not in mixed
    out = read("사기", "상해", date="2020.1.1")
    assert out.startswith(f"## status: ok\n## 죄명: 사기, 상해\n- id → 죄명: {ID('사기')} → 사기 · {ID('상해')} → 상해\n")
    seven = [ID(c) for c in ("사기", "상해", "폭행", "협박", "절도", "횡령", "배임")]
    assert "- 한 번에 죄명 6개까지 읽는다 — 빠진 죄명: 배임" in sa.sentencing_read(CTX, seven, None)


def test_every_id_the_search_gives_is_read():
    # the invariant of the split: no table stands between the two tools, so the read never refuses a search's id
    from lawful_mcp.harness_local.deps import open_db

    with open_db() as conn:
        spellings = [r[0] for r in conn.execute("SELECT DISTINCT charge_norm FROM prec_defendant_charges")]
    queries = spellings + ["성폭력범죄의처벌등에관한특례법위반", "특가법위반", "직무집행방해", "사기방조", "위증교사", "음주운전"]
    found = {i for q in queries for i in re.findall(r"(?m)^- id: (\S+) · ", search(q))}
    assert len(found) > 500
    for i in sorted(found):
        out = sa.sentencing_read(CTX, [i], None)
        assert out.startswith(("## status: ok\n", "## status: no_guideline\n")), i
        assert f"\n- id → 죄명: {i} → {se.charge_of(i)}\n" in out and f"입력한 죄: {se.charge_of(i)}\n" in out, i


def test_the_date_is_given_or_null_and_a_charge_without_a_guideline_says_what_to_do():
    none = read("사기")   # null: today's wording, said so
    assert "\n행위 시점이 없어(offense_date null) 현행 문언의 형이다." in none
    month = read("사기", date="2017.8.")
    assert "\n행위 시점이 연·월뿐이라 그 달 1일로 읽었다. 행위 시점(2017-08-01)에 시행된 문언의 형이다." in month
    for unreadable in ("2017", "모름", "2021년경", "작년 봄"):
        out = read("사기", date=unreadable)
        assert out.startswith("## status: bad_offense_date") and "날짜가 아예 없을 때만 null" in out, unreadable
    # lawful-mcp: in the bundled sample's corrected data 건조물침입 is under the 주거침입범죄 guideline; 직무유기
    # (형법 제122조) is a charge outside the guidelines.
    out = read("직무유기")
    assert out.startswith("## status: no_guideline") and "## 양형 판단 규칙" in out and "## 법정형" not in out
    assert ("\n- 이 죄는 양형기준에 없다. 권고 형량범위와 양형인자가 없다. 법정형은 `statute_search('형법 제122조')`로 조문을 "
            "찾아 행위 시점의 문언에서 확인하고, 형은 아래 실제 선고 통계와 비교 판례로 판단한다.\n") in out
    assert "## 근거 조문" not in out and "## 죄 조합별 (1심) — 입력한 죄: 직무유기" in out
    assert "`statute_search('도로교통법')`" in read("도로교통법위반")   # no article in the charge table: the statute
    both = read("사기", "직무유기")
    assert both.startswith("## status: ok") and "## 죄: 직무유기\n- 이 죄는 양형기준에 없다." in both


def test_no_tool_text_shows_a_real_id():
    # an id written into a description or an example could be read without a search
    from lawful_mcp.harness_local.deps import open_db

    texts = "\n".join([t.__doc__ for t in agents.TOOLS] + [se._TAIL, se._CHOOSE, se._NOT_A_NAME, sa.RULES])
    assert "죄명#xxxx" in texts
    for name, check in re.findall(r"([^\s\"'\[\](),:#]+)#([0-9a-f]{4})\b", texts):
        assert ID(name) != f"{name}#{check}", name
    with open_db() as conn:
        official = [r[0] for r in conn.execute("SELECT name FROM official_charges")]
    assert not [n for n in official if ID(n) in texts]


def test_an_alias_written_with_the_statutes_short_name_is_the_alias():
    # the alias table writes statutes in full (교통사고처리특례법위반(업무상과실치상)): the short name reaches the same line
    from lawful_mcp.harness_local.deps import open_db

    with open_db() as conn:
        index = ci.OfficialCharges(conn)
    long, short = "교통사고처리특례법위반(업무상과실치상)", "교특법위반(업무상과실치상)"
    assert index.alias[long][0] == "교통사고처리특례법위반(치상)" and short not in index.alias
    r = index.resolve(short)
    assert (r.kind, r.key, r.alias_from) == ("exact", "교통사고처리특례법위반(치상)", (short, "교통사고처리특례법위반(치상)"))
    assert search(short).replace(short, "□") == search(long).replace(long, "□")
    assert "- 검색어 풀이: 별칭: 「교특법위반(업무상과실치상)」 → 「교통사고처리특례법위반(치상)」" in search(short)
    # a parenthetical that is no alias stays a statute's list, as before
    assert index.resolve("교특법위반(없는말)").kind == "statute_exact"


def test_name_maps_are_read_from_the_database():
    conn = sqlite3.connect(":memory:")
    conn.executescript("""
        CREATE TABLE st_statutes (law_id TEXT, name TEXT, short_name TEXT, kind TEXT, history_status TEXT,
            effective_date TEXT, change_kind TEXT);
        CREATE TABLE statute_aliases (alias TEXT PRIMARY KEY, statute_name TEXT NOT NULL, how TEXT NOT NULL);
        INSERT INTO statute_aliases VALUES ('특가법', '특정범죄 가중처벌 등에 관한 법률', '약칭'),
            ('해사안전법', '해상교통안전법', '분리 승계');
    """)
    # A split successor is for charge names only: a statute search keeps the name's own statute.
    assert statutes.statute_aliases(conn) == {"특가법": "특정범죄 가중처벌 등에 관한 법률"}
    laws = ci.LawNames(conn)
    assert laws.alias["특가법"] == "특정범죄가중처벌등에관한법률" and laws.alias["해사안전법"] == "해상교통안전법"


def test_the_statistics_lead_with_the_kinds_and_split_by_a_stated_prior_record():
    # 12/7: each kind's most common sentence, the sample's noted circumstances, and the prior-record split (under 30
    # convictions it splits nothing and gives the count only — 12/9, as a band under 30 does)
    usual = ss._common_line([row(1, "imprisonment", 6, probation=1), row(2, "imprisonment", 6, probation=1),
                             row(3, "imprisonment", 8), row(4, "fine", fine=3_000_000)])
    assert usual == "- 형종마다 가장 많이 선고된 형: 징역 6월(집행유예) 2건 · 벌금 3,000,000원 1건"

    def records(priors):
        return {(i, "A"): {"prior_same": "예" if i < priors else "아니오", "repeat_or_probation": "없음",
                           "settlement": "예" if i % 4 == 0 else "없음", "restitution": "없음", "magnitude": ""}
                for i in range(40)}

    rows = [row(i, "imprisonment", 6) for i in range(40)]
    kept, lines = ss._split(None, rows, {}, None, True, records(32))
    assert len(kept) == 32 and lines == ["- 전과: 유죄 40건 가운데 동종 전과·누범·집행유예 중 범행이 판결에 적힌 32건. "
                                         "아래 형종·중앙값·비교 판례는 이 32건의 것이다"]
    kept, lines = ss._split(None, rows, {}, None, True, records(20))
    assert kept == rows and lines == ["- 동종 전과·누범·집행유예 중 범행이 적힌 판결은 유죄 40건 중 20건(30건 미만)이라 "
                                      "전과로는 좁히지 않았다"]
    assert ss._split(None, rows, {}, None, False, records(32)) == (rows, [])
    assert ss._shares_line(rows, records(20)) == ["- 이 표본 판결이 양형 이유에 적은 사정(양형 사정을 뽑아 둔 40건 중): "
                                                  "합의·처벌불원 25% · 피해 회복 0% · 동종 전과 없음 50%"]


def test_the_statistics_split_by_the_band_of_a_given_size():
    # 12/7 review: the band path — the judgments whose noted size falls in the given size's band, only from 30 up;
    # a judgment without a readable size drops out of the band
    rows = [row(i, "imprisonment", 6) for i in range(42)]
    noted = {(i, "A"): {"magnitude": "3,500만 원을 편취" if i < 35 else "2억 원을 편취" if i < 40 else "액수 불상"}
             for i in range(42)}
    kept, lines = ss._split(None, rows, {"amount_won": 40_000_000}, None, False, noted)
    assert kept == rows[:35] and lines == ["- 구간: 금액 1천만 원 이상 5천만 원 미만 — 유죄 42건 가운데 금액이 판결에 적힌 40건 중 "
                                          "35건. 아래 형종·중앙값·비교 판례는 이 35건의 것이다"]
    kept, lines = ss._split(None, rows, {"amount_won": 300_000_000}, None, False, noted)
    # 12/9: a band under 30 gives its number of judgments, not their sentence kinds
    assert kept == rows and lines == ["- 금액 1억 원 이상 5억 원 미만인 판결은 유죄 42건 중 5건(30건 미만)이라 이 구간으로는 "
                                      "좁히지 않았다"]



def test_counterparts_and_family_come_from_the_mapping_tables_source_crimes():
    # 교특법 §3 ① takes 형법 §268 as its source crime; §268 also holds the medical and industrial cases, so the name
    # is never changed for the model — both are shown (`family`), the facts decide.
    from lawful_mcp.harness_local.deps import open_db

    with open_db() as conn:
        idx = ci.official_index(conn)
        assert "교통사고처리특례법위반(치상)" in idx.counterparts("업무상과실치상")
        assert idx.counterparts("사기") == ["특정경제범죄가중처벌등에관한법률위반(사기)"]   # not 특경법 §3's 공갈·횡령·배임
        assert idx.family("사기") == ["사기", "특정경제범죄가중처벌등에관한법률위반(사기)"]
        assert idx.family("특정경제범죄가중처벌등에관한법률위반(사기)")[0] == "사기"
        assert idx.family("공무집행방해") == []
        assert set(idx.variants("상해")) >= {"특수상해", "상습상해", "상해미수"} and "상해" in idx.variants("특수상해")
        assert idx.variants("교통사고처리특례법위반(치상)") == []


def test_a_parenthetical_another_law_holds_is_read_on_its_own():
    # 12/8 input check: 「성폭력처벌법위반(강제추행)」, 「도로교통법위반(업무상과실치상)」 listed only the named law's charges
    from lawful_mcp.harness_local.deps import open_db

    with open_db() as conn:
        idx = ci.official_index(conn)
        r = idx.resolve("성폭력처벌법위반(강제추행)")
        assert r.kind == "statute_exact" and r.inner[0] == "강제추행"
        assert idx.resolve("도로교통법위반(업무상과실치상)").inner[:2] == ("업무상과실치상", "교통사고처리특례법위반(치상)")
        assert idx.resolve("형사소송법위반(공무집행방해)").inner == ("공무집행방해",)
        assert idx.similar("형법위반(방해공무)")[0] == "공무집행방해"   # not 민법위반 · 상법위반 by "법위반"
    out = search("도로교통법위반(치상)")
    assert "- 검색어 풀이: 죄명 목록(도로교통법) — '(치상)': 이 법률의 공식 죄명(대검 죄명표)이 아니다" in out
    assert "\n괄호 안의 말로 찾은" in out and ids(out)[0] == "교통사고처리특례법위반(치상)"
    assert "\n공식 죄명(도로교통법):\n" in out and "도로교통법위반(음주운전)" in ids(out)
    other = search("형사소송법위반(공무집행방해)")   # a statute without detailed charges: its bare name, and X on its own
    assert ids(other) == ["형사소송법위반", "공무집행방해"] and "괄호 안은 이 법률의 죄명이 아니다" in other


def test_dates_sizes_and_article_numbers_are_read_as_written():
    co = importlib.import_module("lawful_mcp.harness_local.tools._coerce")
    assert co.to_iso_date("2017. 8. 5.경") == co.to_iso_date("2017. 8. 5. 14:00경") == "20170805"
    assert co.to_iso_date("17.8.5") is None and co.to_iso_date("2017.2.30") is None
    # a year and month only is the 1st of the month, and said so (12/8: every unreadable date of the record was one)
    for sent in ("2017.8.", "2017.8", "2017. 8.경", "2017년 8월", "2017-08"):
        assert co.to_iso_date(sent) == "20170801" and co.year_month_only(sent), sent
    assert not co.year_month_only("2017.8.1") and not co.year_month_only("20170801")
    for sent in ("2017", "2017년", "2017.13", "17.8", "8.5", "모름", "2021년경"):
        assert co.to_iso_date(sent) is None and not co.year_month_only(sent), sent
    assert "연·월뿐" not in read("사기", date="2017.8.5")
    assert sa._number_arg("3,500만원", "원") == 35_000_000 and sa._number_arg("1억 2천만원", "원") == 120_000_000
    assert sa._number_arg("전치 4주", "일") == 28 and sa._number_arg("0.124%") == 0.124
    assert read("도로교통법위반(음주운전)", blood_alcohol=12.4).startswith("## status: bad_blood_alcohol")


# ---------------------------------------------------------------- 2026-12-09 review fixes
def test_a_source_crime_is_read_at_the_offense_date_too():
    # 상습사기 = 사기 ×1.5. 사기 was 10년 · 2,000만원 until 2025. 12. 23.: the provision's own date alone gave a 2022
    # offence today's 30년 · 7,500만원 under 「행위 시점에 시행된 문언의 형이다」.
    then = read("상습사기", date="2022.5.1")
    assert "  · 원범죄 형법 §347 — 사기: (원범죄의 형 ×1.5 반영) 자유형 180월(15년) 이하 · 벌금 30,000,000원 이하" in then
    now = read("상습사기")
    assert "  · 원범죄 형법 §347 — 사기: (원범죄의 형 ×1.5 반영) 자유형 360월(30년) 이하 · 벌금 75,000,000원 이하" in now
    # without a date the source crime's change is named as the crime's own is
    assert "형이 바뀐 시행일: 형법 §351 2025. 12. 23." in now and "형이 바뀐 시행일: 형법 §347 2025. 12. 23." in read("사기")
    # a source crime the wording of the date does not hold (특수강요, 형법 §324 ② from 2016. 1. 6.) has no penalty then:
    # the line says the crime was not at that article, not that the database lacks it
    joint = read("폭력행위등처벌에관한법률위반(공동강요)", date="2014.12.30")
    assert "  · 원범죄 형법 §324 ① — 강요: (원범죄의 형 ×1.5 반영) 자유형 90월(7년6월) 이하\n" in joint   # no fine before 2016
    # lawful-mcp: in the bundled sample's corrected data the charge takes 강요 (§324 ①) alone as its source crime,
    # so no line names 특수강요 (the research sample lists it with no penalty at that date).
    assert "원범죄 형법 §324 ②" not in joint
    assert "이 DB에 원범죄" not in joint


def test_a_candidate_without_mapped_articles_is_not_said_to_have_none_in_the_database():
    # 살인예비 has no mapping row, but 형법 §255 is in the database: the line sends the model to statute_search
    # and no longer says the database holds no article.
    out = search("살인예비")
    assert "- 조문 원문을 싣지 못한 후보: 살인예비(형법 §255 ①)" in out and "이 DB에 조문이 없다" not in out


def test_an_old_name_without_a_statute_shows_no_article_and_points_nowhere():
    # 간통: the charge table gives it no statute — the name stood in the article's place and the read said
    # statute_search('간통'), which finds nothing.
    # lawful-mcp: the bundled sample's corrected charge table gives 간통 its repealed article (형법 §241), and no
    # name in it is without a statute; the read still does not point to statute_search('간통').
    out = search("간통")
    assert f"- id: {ID('간통')} · 형법 §241 · 양형기준 없음 · " in out
    data = read("간통")
    assert "- '간통': 옛 죄명표 표기다" in data and "statute_search('간통')" not in data


def test_a_statutes_own_list_does_not_say_to_search_by_the_statute_again():
    by_statute = "- 여기에 없으면 법률명('<법률명>위반')으로 다시 찾는다"
    assert by_statute in search("사기") and by_statute in search("음주운전")
    assert by_statute not in search("도로교통법위반") and by_statute not in search("도로교통법위반(치상)")
    assert "sentencing_read 로 읽는다." in search("도로교통법위반")
    # a word that leads to a statute's list is not the statute's name: the charge may be under another statute
    for word, statute in (("마약", "마약류관리에관한법률"), ("성폭력", "성폭력범죄의처벌등에관한특례법")):
        assert f"죄명 목록({statute})" in search(word) and by_statute in search(word), word
        assert by_statute not in search(statute + "위반"), statute
    assert by_statute not in search("성폭력처벌법위반")   # the statute's short name is its name
    # however the statute is named — 「죄」 or a word after it: searching by its name again brings the same list
    for query in ("도로교통법위반죄", "성폭력처벌법 처벌"):
        assert "죄명 목록(" in search(query) and by_statute not in search(query), query
    assert "죄명 목록(마약류관리에관한법률)" in search("마약죄") and by_statute in search("마약죄")   # still the word


def test_a_term_of_a_year_or_more_is_also_written_in_years():
    assert sa._span(None, 60, "월") == "60월(5년) 이하" and sa._span(36, None, "월") == "36월(3년) 이상"
    assert sa._span(18, 180, "월") == "18~180월(1년6월~15년)" and sa._span(None, 6, "월") == "6월 이하"
    assert sa._span(6, 36, "월") == "6~36월(6월~3년)" and sa._span(None, 5_000_000, "원") == "5,000,000원 이하"
    assert "- 형법 §347: 자유형 240월(20년) 이하 · 벌금 50,000,000원 이하" in read("사기")


def test_a_size_given_and_not_used_is_said():
    out = read("상해", date="2021.7.6", treatment_days=0, prior_record=False)
    assert ("- 쓰지 않은 인자: treatment_days 0(0 이하) · prior_record false(true 일 때만 좁힌다) — 실제 선고 통계를 "
            "이 값으로 좁히지 않았다.") in out
    assert "쓰지 않은 인자" not in read("상해", date="2021.7.6", treatment_days=14, prior_record=True)
    assert "쓰지 않은 인자" not in read("상해", date="2021.7.6")


def test_date_notes_say_what_can_be_done():
    co = importlib.import_module("lawful_mcp.harness_local.tools._coerce")
    # a period and a year alone are not read: the message says what to send for them
    assert "기간이면 시작일, 연도만 알면 그 해 1월 '2013.1.'" in co.BAD_DATE_MESSAGE
    assert co.BAD_DATE_MESSAGE in read("사기", date="2013") and co.to_iso_date("2013.1.") == "20130101"
    # null is sent when the facts give no date: the changed penalty is named, not a call the model cannot make
    undated = read("사기")
    assert "형이 바뀐 시행일: 형법 §347 2025. 12. 23. — 그 전 행위의 형은 offense_date 를 넣어야 나온다." in undated
    assert "다시 부른다" not in undated
    # before the table's first wording the penalty line ends there (the article section says what it shows)
    assert "- 형법 §347: 법정형을 정하지 못했다 — 이 DB에 행위 시점 문언의 법정형이 없다\n" in read("사기", date="1950.1.1")


def test_the_rules_read_the_penalty_table_and_name_no_kind_of_question():
    rules = sa.RULES
    # rule 1: 자유형 is 징역 or 금고 by the article; a line without a maximum under ×k has the general maximum ×k —
    # 「그 상한에 ×k 한다」 read as multiplying a stated maximum again (rule 3 forbids that)
    assert "아래 「법정형」의 형(자유형이 징역인지 금고인지는 근거 조문)" in rules
    assert "그 줄에 「원범죄의 형 ×k 반영」이 붙어 있으면 그 ×k 다(50년" in rules and "그 상한에 ×k" not in rules
    # rule 5: no sentence about what "questions" leave out
    assert "사실관계에 적히지 않은 사정을 없다고 단정하지 않는다." in rules and "질문에 흔히 빠지는" not in rules
    assert len(rules) <= 2_019   # not longer than before these changes


def test_the_guideline_says_it_does_not_cover_an_attempt_or_an_accessory():
    # the guideline book: no guideline for an attempt (살인범죄 apart) or an accessory; an instigator is covered
    attempt = "- 양형기준은 미수범에 적용되지 않는다(양형기준 해설) — 이 기준은 기수의 것이다.\n"
    assert "## 양형기준 — 사기범죄\n" + attempt in read("사기미수")
    assert "- 양형기준은 방조범에 적용되지 않는다(양형기준 해설) — 이 기준은 정범의 것이다.\n" in read("사기방조")
    assert "적용되지 않는다(양형기준 해설)" not in read("사기교사") and "적용되지 않는다(양형기준 해설)" not in read("사기")
    assert "적용되지 않는다(양형기준 해설)" not in read("살인미수")
    both = read("사기", "사기미수")   # the guideline is shown once; the note stays with the attempt
    assert "## 양형기준 — 사기범죄 — 위 사기 항목과 같다\n" + attempt in both


def test_a_statutes_bare_name_says_its_provisions_are_the_guidelines_not_all():
    out = read("근로기준법위반")
    assert "양형기준이 다루는 벌칙 조항만 실었다 — 이 법률의 다른 벌칙은 statute_search 로 확인한다.\n" in out
    assert "이 죄명의 조항은 이것이 전부다" not in out
    assert "이 죄명의 조항은 이것이 전부다" in read("상습사기")   # a charge name keeps it
    # a row the guidelines leave out (주식회사등의외부감사에관한법률 §39 ②) makes that sentence false: the other one
    from lawful_mcp.harness_local.deps import open_db

    with open_db() as conn:
        rows = penalty.read_charge(conn, "근로기준법위반").provisions
    mixed = [*rows, replace(rows[0], article_num=999, paragraph=None, category_id=None)]
    text = sa._penalty_section(mixed, None, True)[1]
    assert "- 근로기준법 §999 — 양형기준 적용범위 밖" in text and "양형기준이 다루는 벌칙 조항만" not in text
    assert "이 법률의 벌칙 가운데 이 DB가 가진 조항만 실었다 — 다른 벌칙은 statute_search 로 확인한다.\n" in text


def test_the_new_tables_are_read_when_there_and_missed_quietly():
    from lawful_mcp.harness_local.deps import open_db

    ci = importlib.import_module("lawful_mcp.harness_local.tools._charge_index")
    sp = importlib.import_module("lawful_mcp.harness_local.tools.statutory_penalty")
    with open_db() as conn:   # the sample has neither table: one successor, nothing marked
        assert ci.OfficialCharges(conn).resolve("도박개장").successors == ("도박장소개설",)
        row = sp.read_charge(conn, "사기").provisions[0]
        assert not row.revised and sa._scope_notes(sp.read_charge(conn, "사기"), row.category_id) == []
        conn.execute("CREATE TEMP TABLE official_successors (old_name TEXT, new_name TEXT, seq INTEGER)")
        conn.executemany("INSERT INTO official_successors VALUES ('도박개장', ?, ?)", [("도박장소개설", 2), ("도박", 1)])
        res = ci.OfficialCharges(conn).resolve("도박개장")
        assert res.successors == ("도박", "도박장소개설")
        assert "옛 죄명표 표기다 — 현행 죄명은 「도박」·「도박장소개설」" in se._how("도박개장", res, False)
        clm_id = conn.execute("SELECT id FROM charge_legal_map WHERE charge_key='사기'").fetchone()[0]
        conn.execute("CREATE TEMP TABLE sg_revised (clm_id INTEGER PRIMARY KEY, basis TEXT, part TEXT)")
        conn.execute("INSERT INTO sg_revised VALUES (?, 'test', NULL)", (clm_id,))
        r = sp.read_charge(conn, "사기")
        assert r.provisions[0].revised == ""
        assert sa._scope_notes(r, r.provisions[0].category_id) == [
            "- 형법 §347: 양형기준 설정 뒤 개정·삭제된 조항이다 — 법정형이 바뀌었다면 이 기준을 그대로 적용하는 것은 "
            "부적절하다(양형기준 해설)."]
        # only part of what the row covers is marked: the table names the part, and the sentence takes it as it is
        conn.execute("UPDATE sg_revised SET part='제2항'")
        r = sp.read_charge(conn, "사기")
        assert sa._scope_notes(r, r.provisions[0].category_id) == [
            "- 형법 §347: 제2항만 양형기준 설정 뒤 개정·삭제됐다 — 그 부분은 법정형이 바뀌었다면 이 기준을 그대로 적용하는 "
            "것은 부적절하다(양형기준 해설)."]


def test_only_a_missing_table_is_read_as_no_rows():
    import pytest

    sg = importlib.import_module("lawful_mcp.harness_local.tools.sentencing_guideline")
    conn = sqlite3.connect(":memory:")
    assert penalty._revised(conn, 1) is None and sg._notes(conn, 1) == []   # no table: nothing marked, no notes
    # a table of another shape is an error, not "no rows": the mark and the notes would vanish with status ok
    conn.execute("CREATE TABLE sg_revised (clm_id INTEGER PRIMARY KEY, basis TEXT)")
    conn.execute("CREATE TABLE sg_notes (category_id INTEGER, subtype_id INTEGER, body TEXT)")
    with pytest.raises(sqlite3.OperationalError, match="no such column"):
        penalty._revised(conn, 1)
    with pytest.raises(sqlite3.OperationalError, match="no such column"):
        sg._notes(conn, 1)


# ---------------------------------------------------------------- 12/9 follow-up: what the patched database asks of the code
def _own_versions(conn, charge):
    """The charge's mapping row, with `clm_versions` shadowed by an empty copy the test fills."""
    row = conn.execute("SELECT * FROM charge_legal_map WHERE charge_key=?", (charge,)).fetchone()
    conn.execute("CREATE TEMP TABLE clm_versions AS SELECT * FROM main.clm_versions WHERE 0")
    return row


def _add_version(conn, row, date, **changed):
    cols = [r[1] for r in conn.execute("PRAGMA temp.table_info(clm_versions)") if r[1] in row.keys() and r[1] != "id"]
    vals = {c: row[c] for c in cols} | changed
    conn.execute(f"INSERT INTO clm_versions (clm_id, effective_date, {', '.join(cols)}) VALUES (?, ?, "
                 f"{', '.join('?' * len(cols))})", (row["id"], date, *vals.values()))


def test_a_provision_whose_latest_wording_has_no_such_crime_says_so_without_a_date():
    from lawful_mcp.harness_local.deps import open_db

    sp = importlib.import_module("lawful_mcp.harness_local.tools.statutory_penalty")
    gone = dict(sentence_kind_options="[]", stat_imp_min_months=None, stat_imp_max_months=None, stat_fine_min_won=None,
                stat_fine_max_won=None, has_life=0, has_death=0, has_conditional_branch=0, branch_options="[]",
                reference_mode=None, fine_formula=None)
    with open_db() as conn:
        row = _own_versions(conn, "사기")
        _add_version(conn, row, "19960701", stat_imp_max_months=120)
        assert sp.read_charge(conn, "사기").provisions[0].penalty   # a wording in force today: the row's penalty
        _add_version(conn, row, "20160106", **gone)                 # the article was repealed
        p = sp.read_charge(conn, "사기").provisions[0]
        assert p.penalty is None and p.reason.startswith("현행 문언에는 이 조·항에 이 죄가 없다")
        assert sp.read_charge(conn, "사기", "2010.1.1").provisions[0].penalty.imp_max == 120
        _add_version(conn, row, "20991231", **gone)                 # a repeal not yet in force changes nothing today
        conn.execute("DELETE FROM clm_versions WHERE effective_date='20160106'")
        assert sp.read_charge(conn, "사기").provisions[0].penalty


def test_the_last_change_is_a_change_of_the_penalty_as_read():
    from lawful_mcp.harness_local.deps import open_db

    sp = importlib.import_module("lawful_mcp.harness_local.tools.statutory_penalty")
    item = {"key": "①", "cond": "제1항", "imp_min_months": None, "imp_max_months": 120, "fine_min_won": None,
            "fine_max_won": 20000000, "sentence_kind_options": ["imprisonment", "fine"]}
    with open_db() as conn:
        row = _own_versions(conn, "사기")
        same = dict(stat_imp_max_months=120, stat_fine_max_won=20000000)
        _add_version(conn, row, "19960701", **same)
        _add_version(conn, row, "20100125", **same, sentence_kind_options='["fine", "imprisonment"]')   # kinds reordered
        assert sp._last_change(conn, row) == ""
        _add_version(conn, row, "20120229", stat_imp_max_months=None, stat_fine_max_won=None, has_conditional_branch=1,
                     branch_options=json.dumps([item, item | {"key": "②", "cond": "제2항"}], ensure_ascii=False))
        assert sp._last_change(conn, row) == ""                                   # one penalty written item by item
        _add_version(conn, row, "20251223", stat_imp_max_months=240, stat_fine_max_won=50000000)
        assert sp._last_change(conn, row) == "20251223"
        _add_version(conn, row, "20270422", stat_imp_max_months=360, stat_fine_max_won=50000000)   # not in force yet
        assert sp._last_change(conn, row) == "20251223"


def test_a_search_counts_convictions_once_and_says_what_one_count_is(monkeypatch):
    se = importlib.import_module("lawful_mcp.harness_local.tools.sentencing_search")
    calls = []
    counted = se.conviction_counts
    monkeypatch.setattr(se, "conviction_counts", lambda *a: calls.append(a[1]) or counted(*a))
    for query in ("사기", "도로교통법위반", "상해(중상해)"):
        calls.clear()
        out = se.sentencing_search(None, query)
        assert len(calls) == 1 and "1심 유죄 선고 수(피고인 한 명이 한 건)" in out
        shown = [line.split(" · ")[0].removeprefix("- id: ").split("#")[0] for line in out.splitlines()
                 if line.startswith("- id: ")]
        assert shown and set(shown) <= set(calls[0])   # every candidate shown was in the one count
