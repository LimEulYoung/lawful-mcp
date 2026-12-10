"""sentencing_read — the sentencing data of the charges chosen: what the record holds on them, in one response.

It takes the ids `sentencing_search` gave (`charge_id`: the official name and its check letters) and reads no name:
an id whose letters do not fit — a bare name, a name altered in copying — is refused, and one such id refuses the
whole call, so no charge of a case drops out quietly. For the charges it shows, without computing anything for the
case:
  - the rules of the judgement (the decision flow, the adjusted statutory range, several charges) — once;
  - for each charge its statutory penalty per provision, branch or source crime at the offense date
    (`statutory_penalty`), and the guideline of each category those provisions fall under (`sentencing_guideline`);
  - the articles' text at the offense date (`statutes.article_sections`);
  - the first-instance sentences of the judgments holding the charges, grouped by how close their charges are
    (`sentence_statistics`).
The model applies the rules to the facts. Each part is read as data and written here, once; nothing is parsed back.

The response is not shortened: over the charge sets of the research database's first-instance defendants it is
about 12,000 characters at the median for 2-6 charges and at most about 37,500.
"""
from __future__ import annotations

import json
import re
from typing import Annotated

from pydantic import BeforeValidator
from pydantic_ai import RunContext

from ..deps import HarnessDeps, open_db
from . import sentencing_guideline as guideline
from ._coerce import BAD_DATE_MESSAGE, OptStrArg, coerce_list, coerce_str, to_iso_date, unreadable_date, year_month_only
from ._magnitude import DAYS, _won, amount_edges
from .sentence_statistics import statistics
from . import statutes
from ._charge_index import official_index
from .sentencing_search import charge_of
from .statutory_penalty import Penalty, Provision, Reading, read_charge

MAX_CHARGES = 6   # charges read per call; the rest are named as left out


# ---------------------------------------------------------------- the rules
# Sources: the Supreme Court Sentencing Commission's 「양형기준 해설」 (how the guidelines are applied, the rules for
# evaluating factors, multiple offences), the 2025 guideline book's [다수범죄 처리기준] and [집행유예 참작사유의
# 평가원칙], and the Criminal Act as in the snapshot. Only the rules that answers use are kept.
#
# ⚠ Rule 2 says that choosing a fine leaves the guideline out: without it the model picks from the imprisonment table
#   in front of it.
# ⚠ Rules 2 and 5 start the kind and the term from the actual sentences, and rule 5 says a circumstance the facts do
#   not state is not thereby absent: the model otherwise picks a prison term near the middle of the recommended range
#   and reads an unstated mitigating circumstance as absent (12/7, the LJP answers — 70% of the wrong ones too heavy;
#   a statement of facts need not state them, 형소법 §323). The sentence names no kind of input (a question, a
#   statement of facts): a user states circumstances too, and what they leave out is as open.
# ⚠ Rule 1 reads the table's two shorthand forms: 「자유형」 (the table does not tell 징역 from 금고 — the article
#   does) and a line without a maximum under 「원범죄의 형 ×k 반영」, whose maximum is the general one ×k (the ×k is
#   applied to the bounds the source crime states, and rule 3 says not to apply it again).
# ⚠ Rule 3 tells a repeat offence from a post-judgment concurrent offence and puts the latter under statutory
#   mitigation: without it the model invents a ground by that name.
# ⚠ A provision aggravating another offence's penalty (상습범, 특가법 …) is already applied in the penalty table's
#   「원범죄의 형 ×… 반영」 rows — rule 3 says so, or the model aggravates twice.
RULES = """## 양형 판단 규칙
법정형 → 형종 선택 → 처단형 → 권고 형량범위 → 선고형 → 집행유예 순으로 좁힌다. 처단형은 선고형이 넘을 수 없는
한계이고, 권고 형량범위는 구속력이 없는 기준이다(벗어나면 판결서에 양형의 이유를 적는다).
1. 법정형 — 아래 「법정형」의 형(자유형이 징역인지 금고인지는 근거 조문). 하한이 없으면(「N월 이하」·「N원 이하」)
   징역·금고 1월(형법 §42), 벌금 5만 원(§45)이다. 상한이 없으면(「N월 이상」) 30년(§42 — 2010. 10. 16. 전 행위는
   15년)이고, 그 줄에 「원범죄의 형 ×k 반영」이 붙어 있으면 그 ×k 다(50년, 2010. 10. 16. 전에는 25년까지).
2. 형종 선택 — 선택형이면 실제 선고의 형종 비율에서 출발해 사건의 경중으로 자유형·벌금 중 하나를 고른다.
   벌금을 고르면 양형기준을 적용하지 않는다(교통·선거·스토킹·동물보호법 범죄만 벌금 기준을 둔다).
3. 처단형 — 고른 형에 형법 §56 순서로 가중·감경한다.
   · 본조 가중: 법정형에 「원범죄의 형 ×… 반영」이 적혀 있으면 이미 반영된 것이니 다시 가중하지 않는다.
   · 누범(§35 — 금고 이상 형의 집행을 마치거나 면제된 뒤 3년 안의 금고 이상 죄): 장기 ×2. 앞 판결 확정 전에 범한
     죄는 누범이 아니라 사후적 경합범이다(아래 6).
   · 법률상 감경(미수 §25 ②, 방조 §32 ②, 심신미약 §10 ②, 자수 §52, 사후적 경합범 §39 ① 등): 장기·단기와 벌금의
     상한·하한 ×½.
   · 경합범 가중(§38): 가장 무거운 죄의 장기·다액 ×1.5까지, 각 죄의 장기·다액을 합한 것을 넘지 못한다. 하한은 각
     죄의 단기 중 가장 높은 것. 가장 무거운 죄가 사형·무기면 그 형으로, 형의 종류가 다르면 병과한다.
   · 작량감경(§53): 법률상 감경과 같이 ×½.
4. 권고 형량범위 — 자유형을 고르면 「권고 형량범위」에서 유형 하나를 고르고, 특별양형인자로 영역(감경·기본·가중)을 정한다.
   · 행위인자끼리, 행위자·기타인자끼리 가중과 감경을 개수로 상쇄한다. 남은 인자가 없으면 기본영역, 한 방향뿐이면
     그 방향. 섞여 남으면 행위인자 쪽이 많거나 같을 때 그 방향, 아니면 특별양형인자를 종합해 정한다.
   · 상쇄하고 남은 특별가중인자가 2개 이상이면 가중영역 상한을, 특별감경인자가 2개 이상이면 감경영역 하한을 1/2
     넓힌다. 일반양형인자는 영역 결정에 쓰지 않는다.
   · 권고 범위가 처단형을 벗어나면 처단형의 상한·하한을 따른다.
5. 선고형 — 권고 범위(벌금이면 처단형) 안에서 실제 선고에서 가장 많이 선고된 형을 기준으로 양형인자로 정한다.
   사실관계에 적히지 않은 사정을 없다고 단정하지 않는다. 집행유예는 3년 이하 징역·금고나 500만 원 이하 벌금일 때 할
   수 있고(§62 ① — 금고 이상 판결 확정 뒤 집행 종료·면제 후 3년 안에 범한 죄는 안 된다), 양형기준의 집행유예
   참작사유로 판단하되 주요사유를 일반사유보다 중하게 본다.
6. 죄가 여럿이면 — 한 행위가 여러 죄(상상적 경합, §40)면 가장 무거운 죄의 형으로 처벌한다. 판결이 확정된 죄와 그
   전에 범한 죄(사후적 경합범, §37 후단)는 양형기준을 적용하지 않고 §39 ①로 정한다(감경·면제할 수 있다). 확정되지
   않은 여러 죄(§37 전단)는 처단형을 위 3의 경합범 가중으로, 권고 범위를 다수범죄 처리기준으로 정한다:
   · 기본범죄(형이 가장 중한 죄, 다른 죄의 권고 상한이 더 높으면 그 죄)의 상한에 다른 죄 상한의 1/2을 더한다
     (3개 이상이면 상한이 높은 두 죄의 1/2과 1/3). 하한은 각 죄의 하한 중 가장 높은 것.
   · 양형기준이 한 범죄로 다루는 것(사기에 딸린 문서 위조·행사 등)은 따로 세지 않는다.
   · 사기·횡령·배임처럼 이득액 등으로 유형을 나누는 죄가 여러 건이면 금액을 합산해 유형을 정한다(유형이 오르면
     하한을 감경한다)."""


# ---------------------------------------------------------------- arguments
def _charges_arg(v: object) -> object:
    """Fold what models send for a list of ids into one: a bare string is one charge, a JSON array string is
    unpacked, non-string items become strings. Pydantic then checks list[str]."""
    if isinstance(v, str):
        parsed = coerce_list(v) if v.lstrip()[:1] == "[" else None
        v = parsed if isinstance(parsed, list) else [v]
    if isinstance(v, (list, tuple)):
        return [x if isinstance(x, str) else json.dumps(x, ensure_ascii=False) for x in v if x is not None]
    return v


ChargeIdsArg = Annotated[list[str], BeforeValidator(_charges_arg)]


_WON_TEXT = re.compile(r"[\d,.\s조억천백만원약금]+")
_DAYS_TEXT = re.compile(r"(\d+)\s*(주|일|개월|달)")


def _number_arg(v: object, unit: str = "") -> object:
    """A size read from the facts: a number, or a string of one ('35,000,000', '0.124%') — or of an amount in Korean
    units ('3,500만원', '1억 2천만원') or a period ('약 2주', '전치 4주', '6개월'). Anything else is left for pydantic to
    reject."""
    if isinstance(v, str):
        s = v.strip().replace(",", "").removesuffix("퍼센트").rstrip("%원일 ")
        try:
            return float(s)
        except ValueError:
            pass
        if unit == "원" and re.search(r"\d", v) and _WON_TEXT.fullmatch(v.strip()):
            return float(_won(v))
        if unit == "일" and (m := _DAYS_TEXT.search(v)):
            return float(int(m.group(1)) * DAYS[m.group(2)])
    return v


OptNumArg = Annotated[float | None, BeforeValidator(_number_arg)]
OptWonArg = Annotated[float | None, BeforeValidator(lambda v: _number_arg(v, "원"))]
OptDaysArg = Annotated[float | None, BeforeValidator(lambda v: _number_arg(v, "일"))]
# A prior record stated in the facts: true, or the words a model may use for it; its denial is "not given".
OptBoolArg = Annotated[bool | None, BeforeValidator(
    lambda v: True if v in ("있음", "예") else None if v in ("없음", "아니오", "아니요", "모름") else v)]


# ---------------------------------------------------------------- one charge
_SUFFIX_RULES = {
    "미수": "죄명의 '미수': 아래 법정형은 기수의 형이다 — 미수는 형법 §25 ② 임의적 감경(규칙 3 처단형 — 법률상 감경)",
    "교사": "죄명의 '교사': 아래 법정형은 정범의 형이다 — 교사는 형법 §31 ① 정범과 같은 형",
    "방조": "죄명의 '방조': 아래 법정형은 정범의 형이다 — 방조는 형법 §32 ② 필요적 감경(규칙 3 처단형 — 법률상 감경)",
}
_NO_RANGE = "이 DB에 형의 범위가 없다(다른 조·항의 예에 따르는 조항 등) — 조문 원문으로 정한다"


def _years(months: int) -> str:
    """Months as the article and the guideline tables write a term: 60 → 「5년」, 18 → 「1년6월」."""
    y, m = divmod(months, 12)
    return (f"{y}년" if y else "") + (f"{m}월" if m or not y else "")


def _span(lo: int | None, hi: int | None, unit: str) -> str:
    """「60월(5년) 이하」 · 「18~180월(1년6월~15년)」 · 「5,000,000~20,000,000원」: a term of a year or more also in
    years — the articles and the recommended ranges are written in years, the table in months."""
    def f(v):
        return f"{v:,}" if unit == "원" else f"{v}"
    given = [v for v in (lo, hi) if v is not None]
    years = f"({'~'.join(_years(v) for v in given)})" if unit == "월" and max(given) >= 12 else ""
    if lo is None:
        return f"{f(hi)}{unit}{years} 이하"
    if hi is None:
        return f"{f(lo)}{unit}{years} 이상"
    return f"{f(lo)}~{f(hi)}{unit}{years}"


def _formula(fm: dict) -> str:
    """{"base_label": "부가세액", "low_mult": 2, "high_mult": 5} → 「부가세액의 2배 ~ 5배」."""
    def n(v):
        return f"{int(v)}" if isinstance(v, float) and v.is_integer() else f"{v}"
    base, lo, hi = fm.get("base_label", "?"), fm.get("low_mult"), fm.get("high_mult")
    opt = " (임의 병과)" if fm.get("is_optional") else ""
    if lo is None and hi is None:
        return base + opt
    if lo == hi or hi is None:
        return f"{base}의 {n(lo)}배{opt}"
    if not lo:
        return f"{base}의 {n(hi)}배 이하{opt}"
    return f"{base}의 {n(lo)}배 ~ {n(hi)}배{opt}"


def _penalty_text(p: Penalty) -> str:
    """「자유형 12~60월 · 벌금 5,000,000~20,000,000원 · 무기」 — the kinds the provision has, each with its range."""
    parts = []
    if p.imp_min is not None or p.imp_max is not None:
        parts.append(f"자유형 {_span(p.imp_min, p.imp_max, '월')}")
    elif "imprisonment" in p.kinds:
        parts.append("자유형(기간은 조문 원문)")
    if p.fine_min is not None or p.fine_max is not None:
        parts.append(f"벌금 {_span(p.fine_min, p.fine_max, '원')}")
    elif p.fine_formula:
        parts.append(f"벌금 {_formula(p.fine_formula)}")
    elif "fine" in p.kinds:
        parts.append("벌금(금액은 조문 원문)")
    parts += [k for k, on in (("무기", p.life), ("사형", p.death)) if on]
    return " · ".join(parts)


def _row(p: Provision) -> str:
    """One provision's penalty, or why the table gives none."""
    text = _penalty_text(p.penalty) if p.penalty else ""
    if not text:
        return f"법정형을 정하지 못했다 — {p.reason or _NO_RANGE}"
    if p.times:
        text = (f"(원범죄의 형 ×{p.times:g} 반영) " if p.times != 1 else "(원범죄의 형과 같다) ") + text
    return text


def _penalty_section(provisions: list[Provision], offense_date: str | None, whole_law: bool = False) -> tuple[str, str]:
    """The statutory penalty of every provision, grouped by article; an article outside the guidelines says so. A
    statute's bare name (「○○법위반」, `whole_law`) has the provisions its guideline covers, not all of the statute's."""
    by_article: dict[str, list[Provision]] = {}
    for p in provisions:
        by_article.setdefault(p.article, []).append(p)
    lines, count = [], 0
    for article, ps in by_article.items():
        # A provision the guidelines leave out (its mapping row has no category): 도로교통법 §148의2 ①, …
        head = f"- {article}" + (" — 양형기준 적용범위 밖" if all(p.category_id is None for p in ps) else "")
        # One line per distinct penalty: an article under two guidelines repeats its rows. Rows of one article
        # without a branch or source crime are told apart by their charge name when their penalties differ.
        named = len({_row(p) for p in ps if not p.where}) > 1
        rows = list(dict.fromkeys((p.where or (p.name if named else ""), _row(p)) for p in ps))
        count += len(rows)
        if len(rows) == 1 and not rows[0][0]:
            lines.append(f"{head}: {rows[0][1]}")
        else:
            lines += [head, *(f"  · {label}: {text}" if label else f"  · {text}" for label, text in rows)]
    if whole_law:   # not all of the statute's penalties; which ones, as far as it is true of every row
        lines.insert(0, ("양형기준이 다루는 벌칙 조항만 실었다 — 이 법률의 다른 벌칙은"
                         if all(p.category_id is not None for p in provisions)
                         else "이 법률의 벌칙 가운데 이 DB가 가진 조항만 실었다 — 다른 벌칙은") + " statute_search 로 확인한다.")
    elif count > 1:
        lines.insert(0, "사실관계에 따라 아래 조항 중 하나가 적용된다. 이 죄명의 조항은 이것이 전부다.")
    if offense_date:
        iso = to_iso_date(offense_date) or ""
        lines.insert(0, ("행위 시점이 연·월뿐이라 그 달 1일로 읽었다. " if year_month_only(offense_date) else "")
                     + f"행위 시점({iso[:4]}-{iso[4:6]}-{iso[6:]})에 시행된 문언의 형이다.")
    else:   # the penalty of today's wording; a changed one may not be the offense's (형법 §1 ①)
        changed = list(dict.fromkeys((p.article, p.changed_on) for p in provisions if p.changed_on))
        lines.insert(0, "행위 시점이 없어(offense_date null) 현행 문언의 형이다." + (
            " 형이 바뀐 시행일: " + " · ".join(f"{a} {int(d[:4])}. {int(d[4:6])}. {int(d[6:])}." for a, d in changed)
            + " — 그 전 행위의 형은 offense_date 를 넣어야 나온다." if changed else ""))
    return "## 법정형", "\n".join(lines)


def _no_guideline(conn, r: Reading) -> list[str]:
    """A charge the guidelines do not cover: no recommended range — where its penalty is found (the article of the
    charge table, or the statute), and that the sentence is judged from the actual sentences below. An old name and
    a repealed law say so."""
    res = r.resolution
    e = official_index(conn).entries.get(r.key)
    unplaced = e is not None and not e.law   # an old name the charge table gives no statute for (간통, 혼인빙자간음)
    if e is not None and e.law and e.article:
        number, _, branch = e.article.partition("의")
        where = f"{e.law} 제{number}조" + (f"의{branch}" if branch else "")
    else:
        where = e.law if e is not None and e.law else res.statute or r.key.removesuffix("위반")
    lines = ["- 이 죄는 양형기준에 없다. 권고 형량범위와 양형인자가 없다. "
             + ("죄명표에 이 죄명의 조문이 적혀 있지 않다 — " if unplaced else
                f"법정형은 `statute_search('{where}')`로 조문을 찾아 행위 시점의 문언에서 확인하고, ")
             + "형은 아래 실제 선고 통계와 비교 판례로 판단한다."]
    if res.law_repealed:
        lines.append(f"- '{res.key}': 그 법률은 폐지되었다 — 후속 법률의 현행 명칭은 `statute_search` 로 확인한다.")
    if res.status == "구법":
        lines.append(f"- '{res.key}': 옛 죄명표 표기다"
                     + (" — 현행 죄명은 " + "·".join(f"'{s}'" for s in res.successors)
                        + "(sentencing_search 결과에 함께 나온다)." if res.successors
                        else "." if unplaced else " — 현행 죄명은 `statute_search` 로 확인한다."))
    return lines


def _charge_head(conn, r: Reading, offense_date: str | None) -> list[tuple[str, str]]:
    """One charge: the rule of a 미수 · 교사 · 방조 on its name, and its penalty table — or, for a charge without a
    guideline, what that means."""
    head = [f"- {n}" for n in r.notes] + [f"- {_SUFFIX_RULES[s]}" for s in r.suffixes]
    if r.kind != "ok":
        return [(f"## 죄: {r.asked}", "\n".join(head + _no_guideline(conn, r)))]
    # 「○○법위반」 without a parenthetical — a statute's name, not a Criminal Act charge that ends in 위반
    whole_law = "(" not in r.key and r.key.endswith("위반") and bool(r.resolution and r.resolution.statute)
    return [(f"## 죄: {r.asked}", "\n".join(head)), _penalty_section(r.provisions, offense_date, whole_law)]


_HOMICIDE = 24   # sg_categories.id of 살인범죄 — the one guideline that covers attempts


def _scope_notes(r: Reading, cat: int) -> list[str]:
    """What the guideline book says of this charge under this guideline: the guidelines do not apply to an attempt
    (살인범죄 apart) or to an accessory — an instigator and a co-principal are covered — and a provision amended or
    repealed after the guideline was set is not to be read with it as it stands."""
    out = [(who, base) for s, who, base in (("미수", "미수범", "기수"), ("방조", "방조범", "정범"))
           if s in r.suffixes and not (s == "미수" and cat == _HOMICIDE)]
    notes = [f"- 양형기준은 {'·'.join(w for w, _b in out)}에 적용되지 않는다(양형기준 해설) — 이 기준은 "
             f"{'·'.join(b for _w, b in out)}의 것이다."] if out else []
    marked: dict[str, list[str]] = {}   # "" the whole provision, or the part the table names (a noun phrase) → the provisions
    for p in r.provisions:
        if p.category_id == cat and p.revised is not None and p.article not in marked.setdefault(p.revised, []):
            marked[p.revised].append(p.article)
    for part, articles in marked.items():
        notes.append(f"- {' · '.join(articles)}: "
                     + (f"{part}만 양형기준 설정 뒤 개정·삭제됐다 — 그 부분은 " if part
                        else "양형기준 설정 뒤 개정·삭제된 조항이다 — ")
                     + "법정형이 바뀌었다면 이 기준을 그대로 적용하는 것은 부적절하다(양형기준 해설).")
    return notes


def _guidelines(conn, r: Reading, shown: dict[int, str]) -> list[tuple[int, str, str | None, list[str]]]:
    """The guideline categories the charge's provisions fall under, as (category, heading, the earlier charge that
    already showed it or None, the book's notes on this charge under it) — a guideline is shown once."""
    categories: dict[int, list[str]] = {}
    for p in r.provisions:
        if p.category_id is not None and p.article not in categories.setdefault(p.category_id, []):
            categories[p.category_id].append(p.article)
    out = []
    for cat, articles in categories.items():
        title = f"## 양형기준 — {guideline.name(conn, cat)}" + (f" ({' · '.join(articles)})" if len(categories) > 1
                                                             else "")
        out.append((cat, title, shown.get(cat), _scope_notes(r, cat)))
        shown.setdefault(cat, r.asked)
    return out


def _guideline_sections(conn, guides: list[tuple[int, str, str | None, list[str]]]) -> list[tuple[str, str]]:
    out = []
    for cat, title, same, notes in guides:
        if same:
            out.append((f"{title} — 위 {same} 항목과 같다", "\n".join(notes)))
        else:
            out += [(title, "\n".join([*notes, guideline.source(conn, cat)])), *guideline.sections(conn, cat)]
    return out


def _render(sections: list[tuple[str, str]]) -> str:
    out = []
    for header, body in sections:
        if header:
            out.append(header)
        body = body.strip("\n")
        if body:
            out.append(body)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip() + "\n"


# ---------------------------------------------------------------- the tool
def sentencing_read(
    ctx: RunContext[HarnessDeps],
    charge_ids: ChargeIdsArg,
    offense_date: OptStrArg,
    amount_won: OptWonArg = None,
    blood_alcohol: OptNumArg = None,
    treatment_days: OptDaysArg = None,
    prior_record: OptBoolArg = None,
) -> str:
    """양형 자료 — sentencing_search 로 고른 죄의 id 목록을 받아 판단 규칙(처단형, 권고영역, 집행유예, 여러 죄), 죄마다의
    법정형과 양형기준(범죄유형별 권고 형량범위, 특별·일반 양형인자, 집행유예 참작사유)과 근거 조문, 그리고 그 죄들이 든
    1심 판결의 실제 선고와 비교 판례를 한 응답으로 돌려줍니다.

    - 사건의 죄를 모두 한 목록으로 넣습니다.

    Args:
      charge_ids: sentencing_search 결과의 id 목록(예: ["죄명#xxxx", "죄명#xxxx"]). 결과에 적힌 그대로 넣습니다 —
        죄명만 넣거나 고쳐 쓴 것은 읽지 않습니다.
      offense_date: 행위 시점(예: '2013.7.30', 연·월만 알면 '2013.7.'). 그 시점의 조문·법정형을 보여 줍니다.
        사실관계에 날짜가 아예 없을 때만 null(현행을 보여 줍니다).
      amount_won: 범죄 금액의 합계(원 — 피해액·이득액·수수액·포탈세액 등, 예: 35000000). 주면 실제 선고 통계를 그
        금액대의 판결만으로 냅니다.
      blood_alcohol: 음주운전의 혈중알코올농도(%, 예: 0.124). 주면 그 농도대의 판결만으로 냅니다.
      treatment_days: 상해의 치료 기간(일, 예: 약 2주 → 14). 주면 그 기간대의 판결만으로 냅니다.
      prior_record: 사건 사실에 동종 전과·누범·집행유예 기간 중 범행이 적혀 있으면 true. 주면 그런 판결만으로 냅니다.
        적혀 있지 않으면 넣지 않습니다(모름 — 전과가 없다는 뜻이 아닙니다).
    """
    asked = _charges_arg(charge_ids) if charge_ids is not None else []   # direct callers skip the schema validator
    ids = list(dict.fromkeys(s for s in (coerce_str(x) for x in (asked if isinstance(asked, list) else [asked]))
                             if s and s.strip() not in ("{}", "None", "null")))
    conn = open_db()
    try:
        # Every id must be one `sentencing_search` gives: its check letters fit its name, and the name is an official
        # one (it reads as itself). One that is not refuses the call — a part of the charges is not read.
        index = official_index(conn)
        names = {i: charge_of(i) for i in ids}
        unknown = [i for i, n in names.items() if n is None or index.resolve(n).key != n]
        if unknown or not ids:
            return ("## status: unknown_id\n"
                    + (f"- 읽지 못한 id: {', '.join(unknown)}\n" if unknown else "")
                    + "- charge_ids 에는 sentencing_search 결과의 id 를 적힌 그대로 넣는다(「죄명#확인 글자」 — 죄명만 넣거나 "
                      "고쳐 쓴 것은 id 가 아니다). 죄마다 sentencing_search 로 찾고, 모든 id 가 맞아야 자료를 준다.\n")
        offense_date = coerce_str(offense_date)
        if unreadable_date(offense_date):
            return (f"## status: bad_offense_date\n- {BAD_DATE_MESSAGE}\n- 사실관계에 날짜가 아예 없을 때만 null 을 "
                    f"넣는다.\n- offense_date: {offense_date}")
        offense_iso = to_iso_date(offense_date)
        if blood_alcohol is not None and float(blood_alcohol) >= 1:
            return ("## status: bad_blood_alcohol\n- blood_alcohol 은 % 단위 숫자다(혈중알코올농도 0.124% → 0.124). "
                    f"받은 값: {blood_alcohol}")
        exclude = getattr(getattr(ctx, "deps", None), "exclude_case_ids", None) or frozenset()

        readings = [read_charge(conn, names[i], offense_date) for i in ids[:MAX_CHARGES]]
        # The governing articles of every charge, statute by statute, each once.
        wanted: dict[int, list[tuple[int, int]]] = {}
        for p in (p for r in readings for p in r.provisions if p.statute_id):
            if (p.article_num, p.branch) not in wanted.setdefault(p.statute_id, []):
                wanted[p.statute_id].append((p.article_num, p.branch))
        given = {k: v for k, v in (("amount_won", amount_won), ("blood_alcohol", blood_alcohol),
                                   ("treatment_days", treatment_days)) if v is not None}
        sizes = {k: float(v) for k, v in given.items() if float(v) > 0}
        # A value given and not used is said: 0 or less is no size, and false does not narrow to judgments
        # without a prior record.
        unused = [f"{k} {v:g}(0 이하)" for k, v in given.items() if k not in sizes]
        unused += ["prior_record false(true 일 때만 좁힌다)"] if prior_record is False else []
        # Amount bands from the type criteria of the guidelines the charges fall under.
        categories = {p.category_id for r in readings for p in r.provisions if p.category_id is not None}
        edges = {"amount_won": amount_edges([c for cat in sorted(categories) for c in guideline.amount_criteria(conn, cat)])}
        _stat_status, stats = statistics(conn, [r.official for r in readings], exclude=exclude,
                                         reference_year=int(offense_iso[:4]) if offense_iso else None, sizes=sizes,
                                         edges=edges, prior=bool(prior_record))
        shown: dict[int, str] = {}
        heads = [_charge_head(conn, r, offense_date) for r in readings]
        guides = [_guidelines(conn, r, shown) for r in readings]

        status = "ok" if any(r.kind == "ok" for r in readings) else "no_guideline"
        head = [f"## status: {status}", f"## 죄명: {', '.join(r.asked for r in readings)}",
                f"- id → 죄명: {' · '.join(f'{i} → {names[i]}' for i in ids[:MAX_CHARGES])}"]
        if ids[MAX_CHARGES:]:
            head.append(f"- 한 번에 죄명 {MAX_CHARGES}개까지 읽는다 — 빠진 죄명: "
                        f"{', '.join(names[i] for i in ids[MAX_CHARGES:])}")
        if unused:
            head.append(f"- 쓰지 않은 인자: {' · '.join(unused)} — 실제 선고 통계를 이 값으로 좁히지 않았다.")
        out = [("", "\n".join(head)), ("", RULES)]
        for charge, guide in zip(heads, guides):
            out += charge + _guideline_sections(conn, guide)
        for sid, articles in wanted.items():
            out += statutes.article_sections(conn, sid, articles, offense_date)
        return _render(out + stats)
    finally:
        conn.close()
