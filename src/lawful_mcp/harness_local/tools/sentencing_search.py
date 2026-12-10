"""sentencing_search — find the charge: a charge name or a statute's name → official charge names, each with its id.

The sentencing data is read by id (`sentencing_read`), and only this tool gives ids: choosing the charge is a step of
its own, taken with the candidates and their articles in view. For one name it shows, choosing nothing for the model:
  - how the name was read (`_charge_index.OfficialCharges.resolve`, unchanged): the name itself, another spelling of
    it, a statute's charges, or only names spelled like it;
  - the candidates, one line each — id, articles, guideline, first-instance convictions: the name found with its
    other forms in the Criminal Act (`variants`) and the special-law charges punishing the same act (`family`); or
    a statute's charges that have a guideline or judgments; or the look-alike names;
  - for a name found, the text of the candidates' articles in today's wording (`statutes.article_sections`): what
    tells a special-law charge from its source crime is in the text, not in the name (특경법 §3: 「5억원 이상」).
    The wording at the offense date is the read's: this tool takes no date and says so.

An id is the official name and four check letters, the start of the name's sha1 (`charge_id`). There is no table to
keep and nothing to store: any official name has an id, the same in every copy of the database, and a recorded call
shows which charge was read. A model cannot write the letters without this tool's result, so the search is not
skipped. Tool descriptions and examples therefore never show a real id.
"""
from __future__ import annotations

import hashlib
import re
from typing import Annotated

from pydantic import BeforeValidator
from pydantic_ai import RunContext

from .._charge import norm_charge
from ..deps import HarnessDeps, open_db
from . import sentencing_guideline as guideline
from . import statutes
from ._charge_index import ARTICLE_REF_RE, OfficialCharges, Resolution, norm_cmp, numeric_charge_tokens, official_index
from ._coerce import coerce_str, fold_str
from .sentence_statistics import conviction_counts
from .statutory_penalty import Reading, article_label, guideline_articles, read_charge

INNER_MAX = 6   # names shown for a parenthetical read on its own


# ---------------------------------------------------------------- the id
def charge_id(name: str) -> str:
    """The id of an official charge name: the name, 「#」 and the first four letters of its sha1."""
    return f"{name}#{hashlib.sha1(name.encode()).hexdigest()[:4]}"


def charge_of(cid: str) -> str | None:
    """The name an id carries, or None when its check letters are not that name's — a bare name, made-up letters and
    a name altered in copying are no ids."""
    name, _, check = cid.strip().rpartition("#")
    name = name.strip()
    return name if name and charge_id(name) == f"{name}#{check.strip().lower()}" else None


# ---------------------------------------------------------------- the query
# A list sent for the one name is folded into a string (several names comma-joined) and answered, not a schema error.
QueryArg = Annotated[str, BeforeValidator(lambda v: fold_str(v) or "")]

# An article written into a name, with the statute before it and the brackets around it: 「(형법 제257조 제1항)」.
_ARTICLE_PART_RE = re.compile(r"[(（]?\s*(?:[가-힣·ㆍ]*법률?\s*)?제\s*\d+\s*조(?:\s*의\s*\d+)?(?:\s*제?\s*\d+\s*항)?"
                              r"(?:\s*제?\s*\d+\s*호)?\s*[)）]?")
_COMMAS = (",", "，", "、")

_NOT_A_NAME = ("- 숫자나 조문 번호가 아니라 죄명을 넣는다(예: 강제추행, 도로교통법위반(음주운전)). 정확한 죄명 표기를 모르면 "
               "'<법률명>위반' 으로 그 법률의 죄명 후보를 받는다.")
_SEVERAL = "- 죄가 여럿이면 죄마다 따로 찾는다(한 번에 죄명 하나)."
_CHOOSE = ("- 같은 행위에 적용될 수 있는 죄가 여럿이다 — 원범죄와, 요건을 더해 그것을 따로 벌하는 특별법 죄. 특별법 죄는 그 "
           "조문의 요건이 사실관계에 해당할 때만 적용되고(특별관계), 해당하지 않으면 원범죄다. 아래 근거 조문의 요건을 "
           "사실과 대조해 하나를 고른다.")
_INNER_HEAD = "괄호 안의 말로 찾은 다른 법률(형법 포함)의 죄명 — 사실관계에 맞으면 고른다:"
_TAIL = "- 자료(법정형·양형기준·실제 선고)는 고른 id 를 적힌 그대로 넣어 sentencing_read 로 읽는다."
# Not under a statute's list of charges the query asked for by the statute's name: that search is already made.
_BY_STATUTE = "- 여기에 없으면 법률명('<법률명>위반')으로 다시 찾는다 — 그 법률의 죄명이 나온다."


def _name_part(asked: str) -> tuple[str | None, bool]:
    """The name in the query, and whether an article written into it was taken off (「사기(형법 제347조)」 → 사기) —
    or None for numbers or an article alone, which name no charge."""
    raw = norm_charge(asked)
    if numeric_charge_tokens(asked) or numeric_charge_tokens(raw):
        return None, False
    if not ARTICLE_REF_RE.search(asked):
        return asked, False
    rest = norm_charge(_ARTICLE_PART_RE.sub(" ", asked))
    if rest and rest != raw and not numeric_charge_tokens(rest) and not ARTICLE_REF_RE.search(rest):
        return rest, True
    return None, False


# ---------------------------------------------------------------- the candidates
def _used(conn, names: list[str], counts: dict[str, int]) -> list[str]:
    """The names with a guideline or judgments, the most convicted first."""
    arts = guideline_articles(conn, names)
    return sorted((n for n in names if n in arts or counts.get(n)), key=lambda n: (-counts.get(n, 0), n not in arts))


def _article_of(index: OfficialCharges, name: str) -> str:
    """The article an official name punishes under (대검 죄명표), or its statute for "<statute>위반" — or "" for an
    old name the charge table gives no statute for (간통, 혼인빙자간음)."""
    e = index.entries.get(name)
    if e is not None and not e.law:
        return ""
    if e is None or not e.law or not e.article:
        return e.law if e is not None and e.law else name.removesuffix("위반")
    return article_label({"statute_name": e.law, "article_no_num": e.article, "article_branch": 0,
                          "paragraph": str(e.hang) if e.hang else None})


def _line(conn, index: OfficialCharges, r: Reading, count: int) -> str:
    """「- id: 죄명#xxxx · 형법 §268 · 양형기준 과실치사상범죄 · 1심 168건」 — the articles and guidelines are those
    `sentencing_read` will show for the id (the mapping table's; without a row, the charge table's article)."""
    articles = list(dict.fromkeys(p.article for p in r.provisions)) or [_article_of(index, r.key)]
    guides = list(dict.fromkeys(guideline.name(conn, p.category_id) for p in r.provisions if p.category_id is not None))
    return (f"- id: {charge_id(r.asked)} · {', '.join(a for a in articles if a) or '조문 정보 없음'}"
            f" · 양형기준 {', '.join(guides) if guides else '없음'} · 1심 {count}건")


def _same_act(index: OfficialCharges, res: Resolution) -> list[str]:
    """The name found and what the same act may be instead, none left out: its other forms in the Criminal Act
    (`variants` — 특수 · 상습 · 미수 · 결과적 가중), the special-law charges punishing the act and their source crime
    (`family`), and a former name's current names. 교사 · 방조 stay on every name: an accomplice's sentences are a
    sample of their own."""
    base, suffix = res.derived or (res.key, "")
    names = [base, *index.variants(base), *index.family(base), *res.successors]
    return [n + suffix for n in dict.fromkeys(names)]


def _how(name: str, res: Resolution, article_off: bool) -> str:
    """The first line: how the name was read — the name itself, another spelling, a statute's charges."""
    if res.kind == "exact" and not res.candidates:
        same = norm_cmp(name) == norm_cmp(res.key)
        notes = [f"일치 — 「{res.key}」" if same else f"별칭: 「{name}」 → 「{res.key}」"]
        if article_off:
            notes.append("조문 표기는 빼고 찾았다")
        if res.suffix_stripped:
            notes.append(f"'{res.suffix_stripped}': 이 법률의 죄명에 붙지 않는다 — 기수 죄명의 id 를 쓴다")
        if res.inner:
            notes.append("괄호 안은 이 법률의 죄명이 아니다 — 괄호 안의 말로 찾은 죄명을 아래에 싣는다")
        if res.status == "구법":
            notes.append("옛 죄명표 표기다" + (" — 현행 죄명은 " + "·".join(f"「{s}」" for s in res.successors)
                                         if res.successors else ""))
        if res.law_repealed:
            notes.append("폐지된 법률이다")
        return " · ".join(notes)
    if res.kind == "exact":   # the bare name of a statute with detailed charges
        return (f"죄명 목록({res.statute}) — 「{res.key}」: 괄호 없는 표기(세부 죄명에 없는 그 밖의 조항 위반)다. "
                "사실관계에 맞는 세부 죄명이 있으면 그것을 고른다.")
    if not res.statute:
        return f"괄호 안이 「{name}」인 죄명 목록 — 적용 법조에 맞는 것을 고른다."
    why = (f"'({res.sub})': 이 법률의 공식 죄명(대검 죄명표)이 아니다" if res.sub
           else "법률명만으로는 죄가 정해지지 않는다")
    return f"죄명 목록({res.statute}) — {why}. 사실관계에 맞는 것을 고른다."


# ---------------------------------------------------------------- the tool
def sentencing_search(ctx: RunContext[HarnessDeps], query: QueryArg) -> str:
    """양형 죄명 찾기 — 죄명이나 법률명으로 공식 죄명(대검찰청 죄명표) 후보를 찾습니다. 후보마다 id·조문·양형기준·1심
    유죄 판결 수를 돌려주고, 죄명이 하나로 정해지면 같은 행위에 적용될 수 있는 다른 죄(특수·상습·미수 죄명, 특별법 죄)와
    후보들의 근거 조문 원문을 함께 돌려줍니다. 법정형·양형기준·실제 선고 자료는 결과의 id 로 sentencing_read 가 줍니다.

    - 죄마다 한 번씩 부릅니다(여러 죄면 호출을 함께 보내도 됩니다).

    Args:
      query: 공식 죄명 하나(판결문에 적는 죄명, 예: 도로교통법위반(음주운전)). 미수·교사·방조는 죄명 끝에 붙입니다(예: 사기미수).
        법률명만 알면 '<법률명>위반'으로 그 법률의 죄명 후보를 받습니다.
    """
    asked = coerce_str(fold_str(query))   # direct callers skip the schema validator
    if not asked:
        return "## status: missing_input\n- query 인자 필요. 죄명 하나(예: 사기, 도로교통법위반(음주운전)) 또는 '<법률명>위반'."
    exclude = getattr(getattr(ctx, "deps", None), "exclude_case_ids", None) or frozenset()
    name, article_off = _name_part(asked)
    if name is None:
        return f"## status: not_found\n## 검색어: {asked}\n{_NOT_A_NAME}"
    conn = open_db()
    try:
        index = official_index(conn)
        res = index.resolve(name)
        several = any(c in name for c in _COMMAS)
        similar = [] if res.kind != "none" or several else list(index.similar(name))
        if res.kind == "none" and not similar:
            lines = ["## status: not_found", f"## 검색어: {asked}",
                     f"- '{name}': 공식 죄명(대검 죄명표)에 없는 표기다. 판결문 죄명 표기(예: 특수상해, "
                     "도로교통법위반(음주운전))로 다시 찾고, 법률명만 알면 '<법률명>위반' 으로 그 법률의 죄명 후보를 받는다. "
                     "형법·군형법의 죄명에는 '위반'이 붙지 않는다(형법위반 → 사기, 공무집행방해)."]
            return "\n".join(lines + ([_SEVERAL] if several else [])) + "\n"

        # The candidates, as groups of (caption, names): the name found and what the act may be instead, a
        # parenthetical read on its own, a statute's charges.
        one = res.kind == "exact" and not res.candidates
        left_out = 0
        same_act = _same_act(index, res) if one else []
        counts = conviction_counts(conn, list(dict.fromkeys(
            [*similar, *res.inner, *res.candidates, *same_act, *([res.key] if res.key else [])])), exclude)
        if similar:
            how = (f"글자가 비슷한 이름일 뿐 — '{name}': 공식 죄명(대검 죄명표)에 없는 표기다. 아래는 글자가 비슷한 공식 "
                   "죄명이고 뜻이 다를 수 있다. 사실관계에 맞는 것이 있을 때만 고른다.")
            groups = [("", similar)]
        else:
            how = _how(name, res, article_off)
            inner = _used(conn, list(res.inner), counts)[:INNER_MAX]
            if one:   # the name found, then the others, the most convicted first
                found = [res.key, *sorted((n for n in same_act if n != res.key), key=lambda n: -counts.get(n, 0))]
                groups = [("", found), (_INNER_HEAD, [n for n in inner if n not in found])]
            else:   # those with a guideline or judgments (all of them when none has), the bare name last
                listed = _used(conn, list(res.candidates), counts) or list(res.candidates)
                left_out = len(res.candidates) - len(listed)
                listed += [res.key] if res.kind == "exact" else []
                groups = [(_INNER_HEAD, [n for n in inner if n not in listed]),
                          (f"공식 죄명({res.statute}):" if inner else "", listed)]
        names = [n for _caption, group in groups for n in group]
        readings = {n: read_charge(conn, n) for n in names}

        body = [_CHOOSE] if one and index.family((res.derived or (res.key,))[0]) else []
        for caption, group in groups:
            if group:
                body += [caption] if caption else []
                body += [_line(conn, index, readings[n], counts.get(n, 0)) for n in group]
        if left_out:
            body.append(f"그 밖 {left_out}개는 뺐다(양형기준도 1심 유죄 판결도 없다).")
        out = ["## status: ok", f"## 검색어: {asked}", f"- 검색어 풀이: {how}",
               f"## 죄명 후보 ({len(names)}) — id · 조문 · 양형기준 · 1심 유죄 선고 수(피고인 한 명이 한 건)", *body]
        if one:   # the candidates' articles, statute by statute, each once — today's wording (the search takes no date)
            wanted: dict[int, list[tuple[int, int]]] = {}
            for p in (p for n in names for p in readings[n].provisions if p.statute_id):
                if (p.article_num, p.branch) not in wanted.setdefault(p.statute_id, []):
                    wanted[p.statute_id].append((p.article_num, p.branch))
            sections = [x for sid, articles in wanted.items()
                        for x in statutes.article_sections(conn, sid, articles, None)]
            # asked §347 and §347의2, the lookup gives §347의2 twice: each section once
            out += [x for section in dict.fromkeys(sections) for x in section if x]
            bare = [f"{n}({a})" for n in names
                    if not readings[n].provisions and (a := _article_of(index, readings[n].key))]
            if bare:
                out.append(f"- 조문 원문을 싣지 못한 후보: {', '.join(bare)} — 조문은 `statute_search` 로 본다.")
        # A statute's list is the search by its name already made — unless a word of the alias table led to it
        # (마약 → 마약류관리에관한법률): the query named no statute, and the charge may be under another one.
        listed_by_statute = not similar and not one and bool(res.statute) and not res.by_word
        return "\n".join([*out, _TAIL, *([] if listed_by_statute else [_BY_STATUTE])]) + "\n"
    finally:
        conn.close()
