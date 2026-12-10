"""The 12/9 whole-harness review, statistics and guideline tables: lines that say whose the statistics are, the
listed-cases and no-joint-judgment branches, the comparable cases' heading, the reading note, the notes under the
guideline's range tables and the section letters on general factors."""

import importlib
import sqlite3

import pytest

ss = importlib.import_module("lawful_mcp.harness_local.tools.sentence_statistics")
guideline = importlib.import_module("lawful_mcp.harness_local.tools.sentencing_guideline")


def row(case_id, kind, months=None, fine=None, probation=0, year=2020, defendant="A"):
    return {"case_id": case_id, "defendant_id": defendant, "sentence_type": kind, "sentence_months": months,
            "fine_amount": fine, "probation": probation, "probation_months": 24 if probation else None,
            "decision_year": year, "term_kind": None, "sentence_months_min": None,
            "case_number": f"2020고단{case_id}", "sentencing_reason": None}


def grouped(monkeypatch, pool, names, **kw):
    """`_actual_sentences` over a made-up pool of (row, charges)."""
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE prec_sentences (case_id INTEGER PRIMARY KEY, raw_v2 TEXT)")
    monkeypatch.setattr(ss, "_fetch_pool", lambda _c, _n, _e: [(r, frozenset(c)) for r, c in pool])
    status, sections = ss._actual_sentences(conn, names, exclude=frozenset(), reference_year=None, **kw)
    return status, [line for heading, lines in sections for line in (heading, *lines)]


def noted(n, priors, size=lambda i: ""):
    return {(i, "A"): {"prior_same": "예" if i < priors else "아니오", "repeat_or_probation": "없음",
                       "settlement": "없음", "restitution": "없음", "magnitude": size(i)} for i in range(n)}


def test_only_the_last_line_that_narrowed_says_whose_the_statistics_are():
    # 12/9 review 꼭-6: 「아래 통계는 … 표본 전체의 것이다」 stood above 「아래 … 이 32건의 것이다」 (a band under 30, then a
    # prior record that narrowed), and two narrowing lines each named a different sample (7 of 264 replayed calls)
    rows = [row(i, "imprisonment", 6) for i in range(48)]
    low = noted(48, 32, lambda i: "혈중알코올농도 0.05%" if i < 7 else "혈중알코올농도 0.15%")
    kept, lines = ss._split(None, rows, {"blood_alcohol": 0.05}, None, True, low)
    assert len(kept) == 32 and lines == [
        "- 혈중알코올농도 0.08% 미만인 판결은 유죄 48건 중 7건(30건 미만)이라 이 구간으로는 좁히지 않았다",
        "- 전과: 유죄 48건 가운데 동종 전과·누범·집행유예 중 범행이 판결에 적힌 32건. 아래 형종·중앙값·비교 판례는 이 32건의 것이다"]
    both = noted(48, 31, lambda i: "혈중알코올농도 0.15%" if i < 40 else "")
    kept, lines = ss._split(None, rows, {"blood_alcohol": 0.15}, None, True, both)
    assert len(kept) == 31 and "\n".join(lines).count("의 것이다") == 1 and lines == [
        "- 구간: 혈중알코올농도 0.08% 이상 0.2% 미만 — 유죄 48건 가운데 혈중알코올농도가 판결에 적힌 40건 중 40건",
        "- 전과: 유죄 40건 가운데 동종 전과·누범·집행유예 중 범행이 판결에 적힌 31건. 아래 형종·중앙값·비교 판례는 이 31건의 것이다"]
    # a band that narrowed, then a prior record that did not: the band line names the sample, and the prior line
    # counts within it (좋-27: the count only, as a band under 30)
    few = noted(48, 5, lambda i: "혈중알코올농도 0.15%" if i < 40 else "")
    kept, lines = ss._split(None, rows, {"blood_alcohol": 0.15}, None, True, few)
    assert len(kept) == 40 and lines == [
        "- 구간: 혈중알코올농도 0.08% 이상 0.2% 미만 — 유죄 48건 가운데 혈중알코올농도가 판결에 적힌 40건 중 40건. "
        "아래 형종·중앙값·비교 판례는 이 40건의 것이다",
        "- 동종 전과·누범·집행유예 중 범행이 적힌 판결은 유죄 40건 중 5건(30건 미만)이라 전과로는 좁히지 않았다"]
    assert not any("표본 전체" in line or "징역" in line for line in lines)


def test_charges_no_judgment_holds_together_say_to_call_with_the_one_that_applies(monkeypatch):
    # 12/9 review 좋-18: 교특법(치상) with 업무상과실치상 (the search lists both to choose from) ended in one line
    pool = ([(row(i, "imprisonment", months=8), {"교통사고처리특례법위반(치상)"}) for i in range(40)]
            + [(row(100 + i, "imprisonment", months=6), {"업무상과실치상"}) for i in range(40)])
    status, lines = grouped(monkeypatch, pool, ["교통사고처리특례법위반(치상)", "업무상과실치상"])
    assert status == "low_n_grid" and lines[-2:] == [
        "## 통계 표본", "- 입력한 죄가 모두 든 1심 유죄 판결이 없다 — 같은 행위에 하나만 적용되는 죄를 함께 넣었다면 적용할 죄만 남겨 "
                      "다시 부른다."]
    assert "- 업무상과실치상만: 유죄 40건 · 징역 40 (100%) · 징역 중앙값 6월" in lines
    # one charge with acquittals only: nothing to call again with
    status, lines = grouped(monkeypatch, [(row(1, "not_guilty"), {"사기"})], ["사기"])
    assert lines[-2:] == ["## 통계 표본", "- 입력한 죄가 모두 든 1심 유죄 판결이 없다."]


def test_listed_cases_say_the_given_values_did_not_narrow_them(monkeypatch):
    # 12/9 review 좋-26: under 30 convictions the given size and prior record were dropped without a word
    pool = [(row(i, "imprisonment", months=6 + i), {"폭행치상"}) for i in range(4)]
    _status, lines = grouped(monkeypatch, pool, ["폭행치상"], sizes={"treatment_days": 14.0}, prior=True)
    assert "- 참고: 유죄 표본이 4건(30건 미만)이라 통계 없이 유죄 사례만 나열한다(치료 기간·전과로 좁히지 않았다)" in lines
    _status, lines = grouped(monkeypatch, pool, ["폭행치상"], sizes={"amount_won": 5e6, "blood_alcohol": 0.1})
    assert any(line.endswith("나열한다(금액·혈중알코올농도로 좁히지 않았다)") for line in lines)
    _status, lines = grouped(monkeypatch, pool, ["폭행치상"])
    assert "- 참고: 유죄 표본이 4건(30건 미만)이라 통계 없이 유죄 사례만 나열한다" in lines


def test_the_comparable_cases_heading_gives_their_order_and_their_number(monkeypatch):
    # 12/9 review 좋-25: the heading always said 「형이 가벼운 순 … 11건」 — a judgment at two cut points is shown once
    # (9 or 10 cases in 19 of 203 replayed responses), and a suspended term stands after a shorter executed one
    pool = ([(row(i, "fine", fine=100_000 * (i + 1)), {"사기"}) for i in range(20)]
            + [(row(50, "imprisonment", months=6), {"사기"}), (row(51, "imprisonment", months=8, probation=1), {"사기"})]
            + [(row(99, "imprisonment", months=12, defendant=d), {"사기"}) for d in "ABCDEFGHIJ"])
    _status, lines = grouped(monkeypatch, pool, ["사기"])
    head = next(line for line in lines if line.startswith("## 비교 판례"))
    shown = sum(line.startswith("- 백분위:") for line in lines)
    assert shown < 11 and head == ("## 비교 판례 (통계 표본의 유죄 판결을 벌금 → 징역·금고 → 무기징역·사형, 그 안에서 금액·형기 순으로 "
                                  f"세워 백분위 0·10·…·100% 자리에서 고른 {shown}건)")
    order = [r["case_id"] for _q, r in ss._stratified_sample([r for r, _c in pool[19:23]])]
    assert order == [19, 50, 51, 99]   # the order the heading states: fine, then terms by length


def test_the_reading_note_says_each_thing_once_and_leaves_the_use_to_the_rules():
    # 12/9 review 꼭-9 · 좋-30 · 좋-22: its last line (「…이 사건의 형을 정해 주는 값이 아니다」) contradicted rules 2 and 5 of
    # the same response; four lines repeated the sample's own lines and the cases' heading; one count is one defendant
    title, text = ss.READING
    assert title == "## 실제 선고 통계 — 읽는 법" and len(text) < 330
    assert "한 건은 피고인 한 명에 대한 선고다" in text and "유죄 30건이 될 때까지" in text
    for gone in ("정해 주는 값", "실무 참고값", "무죄는", "전과가 있다고", "구간이 30건 미만", "비교 판례는"):
        assert gone not in text, gone


@pytest.fixture
def conn():
    from lawful_mcp.harness_local.deps import open_db
    with open_db() as c:
        yield c


NOTES = "CREATE TEMP TABLE sg_notes (id INTEGER PRIMARY KEY, category_id INTEGER, subtype_id INTEGER, seq INTEGER, " \
        "text TEXT, page INTEGER)"


def test_notes_under_the_range_tables_follow_the_type_list(conn):
    # 12/9 data review 3: the guideline's notes under a range table (a fine or a prison term chosen by prior record,
    # 살인미수's reduction, …) were in no table. `sg_notes` hangs them on the section's first type, as `sg_factors`.
    # lawful-mcp: the bundled sample has `sg_notes` with the guideline's own notes (the research sample has no such
    # table yet), so the test's empty table stands in for it from the start.
    conn.execute(NOTES)
    before = guideline._type_table(conn, 7)   # 교통범죄: sections A–E; an empty table — the type list alone
    assert "※" not in before[1] and before[1].count("\n- ") == 14
    first = {tag: leaf for leaf, tag in reversed(guideline.section_tags(conn, 7).items())}   # a section's first type
    conn.executemany("INSERT INTO sg_notes (category_id, subtype_id, seq, text) VALUES (?,?,?,?)", [
        (7, first["C"], 1, "1유형 가중영역이라도 벌금형을 선택할 수 있다"), (7, first["B"], 2, "둘째 주석"),
        (7, first["B"], 1, "1, 2유형: 동종 전과가 3회 이상이면 징역형을 권고"), (21, 0, 1, "다른 범죄군의 주석")])
    heading, body = guideline._type_table(conn, 7)
    assert heading == before[0] and body.startswith(before[1] + "\n- ※ ")
    assert body[len(before[1]) + 1:].split("\n") == ["- ※ [B] 1, 2유형: 동종 전과가 3회 이상이면 징역형을 권고", "- ※ [B] 둘째 주석",
                                                     "- ※ [C] 1유형 가중영역이라도 벌금형을 선택할 수 있다"]
    # a note the guideline repeats under another table is one line with both letters, where it first stands
    conn.execute("INSERT INTO sg_notes (category_id, subtype_id, seq, text) VALUES (7, ?, 1, '둘째 주석')", (first["D"],))
    assert guideline._type_table(conn, 7)[1][len(before[1]) + 1:].split("\n") == [
        "- ※ [B] 1, 2유형: 동종 전과가 3회 이상이면 징역형을 권고", "- ※ [B·D] 둘째 주석",
        "- ※ [C] 1유형 가중영역이라도 벌금형을 선택할 수 있다"]
    # a category with one section has no letters
    one = next(c for (c,) in conn.execute("SELECT id FROM sg_categories ORDER BY id") if not guideline.section_tags(conn, c))
    leaf = conn.execute("SELECT MIN(id) FROM sg_subtypes WHERE category_id=? AND type_criterion IS NOT NULL", (one,)).fetchone()[0]
    conn.execute("INSERT INTO sg_notes (category_id, subtype_id, seq, text) VALUES (?,?,1,'주석 하나')", (one, leaf))
    assert guideline._type_table(conn, one)[1].endswith("\n- ※ 주석 하나")


def test_general_factors_carry_their_section_letters(conn):
    # 12/9 data review 34: only special factors carried the letters, so 「생계형 범죄(1유형)」 — a general factor of
    # 음주·무면허운전 [B] — read as any section's first type
    catalog = guideline.read_catalog(conn, 7)
    general = {f.text: f.note for f in catalog["guideline"] if not f.special}
    assert general["생계형 범죄(1유형)"] == "B" and general["호의에 의한 무상동승자인 경우"] == "C·D"
    sections = dict(guideline._factor_sections(catalog))
    special = next(b for h, b in sections.items() if h.startswith("## 특별양형인자"))
    plain = next(b for h, b in sections.items() if h.startswith("## 일반양형인자"))
    assert "\n- [B] 생계형 범죄(1유형)\n" in plain and plain.startswith("[일반/")   # groups as before, letters on lines
    assert special.startswith("- [A]가 붙은 인자는") and "[A]가 붙은 인자는" not in plain   # the letters explained once
    for (cat,) in conn.execute("SELECT id FROM sg_categories").fetchall():
        tags = guideline.section_tags(conn, cat)
        leaves = {r[0] for r in conn.execute(
            "SELECT id FROM sg_subtypes WHERE category_id=? AND type_criterion IS NOT NULL", (cat,))}
        for f in guideline.read_catalog(conn, cat)["guideline"]:
            if f.note:
                assert set(f.note.split("·")) == {tags[t] for t in f.types}, (cat, f.text)
            else:
                assert f.types == leaves or not tags, (cat, f.text)


def test_a_section_without_factor_rows_of_its_own_still_reads(conn):
    # 12/9 data review 4: the 성범죄 injury sections lose their derived factor rows (the book gives them a note under
    # the range table instead) — the type list keeps the section, its note says which table to use, no factor names it
    tags = guideline.section_tags(conn, 28)
    injury = sorted({leaf for leaf, tag in tags.items() if tag in "GHI"})
    # lawful-mcp: the bundled sample carries the corrected tables — the injury sections have no factor rows and
    # their notes are in `sg_notes` — so the test reads them as they are (the research one builds that state).
    own = {r[0] for r in conn.execute("SELECT DISTINCT subtype_id FROM sg_factors WHERE category_id=28")} & set(injury)
    sections = dict(guideline.sections(conn, 28))
    table = sections["## 권고 형량범위 — 범죄유형별"]
    assert not own and all(f"- [{tags[leaf]}] " in table for leaf in injury)
    assert "\n- ※ [G] 양형인자는, 강간죄(13세 이상 대상)" in table
    letters = {x for f in guideline.read_catalog(conn, 28)["guideline"] for x in f.note.split("·") if x}
    assert letters and not letters & {tags[leaf] for leaf in injury}
def test_a_life_sentence_is_spelled_one_way():
    # 12/9 review: 「무기징역·사형」 in the kinds and 「무기징역/사형」 on a case's sentence line
    assert ss._sentence_str(row(1, "life")) == "무기징역·사형" == ss.KIND_NAME["life"]


# ---------------------------------------------------------------- 12/9 follow-up: the patched database's tables
def test_a_former_name_with_several_current_names_names_them_all_and_stays_a_pool_of_its_own():
    from lawful_mcp.harness_local.deps import open_db

    ci = importlib.import_module("lawful_mcp.harness_local.tools._charge_index")
    old = "폭력행위등처벌에관한법률위반(집단·흉기등상해)"
    with open_db() as c:
        index = ci.OfficialCharges(c)   # the sample has no `official_successors`: the charge table's one successor
        assert ss._former_names(index, "특수상해") == [old] and old not in ss._umbrella_names(c, index, "특수상해")
        c.execute("CREATE TEMP TABLE official_successors (old_name TEXT, new_name TEXT, seq INTEGER)")
        c.executemany("INSERT INTO official_successors VALUES (?, ?, ?)", [(old, "특수상해", 1), (old, "특수폭행", 2)])
        index = ci.OfficialCharges(c)
        assert "- 참고: '%s': 옛 죄명표 표기(판결 당시 표기) — 현행 죄명은 '특수상해'·'특수폭행'" % old in ss._name_notes(
            c, index, index.resolve(old), frozenset())
        for current in ("특수상해", "특수폭행"):   # a name that covered several charges mixes them: not "the same act"
            assert old not in ss._former_names(index, current) and old in ss._umbrella_names(c, index, current)


def test_an_amount_band_under_ten_million_won_is_written_in_man():
    mg = importlib.import_module("lawful_mcp.harness_local.tools._magnitude")
    assert [mg._eok(w) for w in (5_000_000, 50_000_000, 150_000_000, 1_000_000_000)] == ["500만", "5천만", "1.5억", "10억"]
    edges = mg.amount_edges(["500만 원 이상 5,000만 원 미만", "5,000만 원 이상 10억 원 미만", "10억 원 이상"])
    assert edges == (5_000_000, 50_000_000, 1_000_000_000)
    assert mg.FACTORS["amount_won"][3](None, edges[0]) == "500만 원 미만"
