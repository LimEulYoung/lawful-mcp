"""precedent_search — judgment retrieval.

OR-mode BM25 over the trigram index and over the morpheme index, fused by RRF, with excerpt previews. When `issue` is
given, the candidate pool is reordered by Jev (the "issue reordering" section below).

A query under 2 characters is an input error. Words of 3+ characters are matched by the trigram index, 2-character
words (charge names such as '사기') by the morpheme index.
"""
from __future__ import annotations

import functools
import logging
import os
import re
import sqlite3
import time
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from typing import Any, Sequence

import httpx
from pydantic_ai import RunContext

from .. import telemetry
from ..deps import HarnessDeps, open_db
from ._coerce import coerce_int, coerce_str
from ._fts import _FTS_OPERATORS, query_tokens as _query_tokens, quoted_or as _quoted_or
from ._morph import kiwi as _kiwi

# Retrieval constants (fixed; not exposed to the model).
# Results returned. In searches that returned 8, 7.5% of the judgments the model went on to cite or read were the
# 8th (7th–8th: 15.7%, 6th–8th: 24.1%); the 8th result makes the response about 14% longer.
LIMIT = 7
RRF_K = 60                  # Reciprocal Rank Fusion parameter
# Candidate pool = LIMIT * OVERSAMPLE, the depth of each ranking: what the issue reordering picks LIMIT from, and the
# slack that still leaves LIMIT when judgments are dropped from the pool (the evaluation's blocked ids). The court
# and year filters need no slack: they apply inside the rankings.
OVERSAMPLE = 5
FTS_OR_MAX_TOKENS = 40      # cap on OR-query tokens
SNIPPET_TOKENS = 256        # snippet() excerpt tokens (≈ characters): enough for the first points of a judgment
PREVIEW_FALLBACK_CHARS = 200   # summary head when no excerpt matched
EXCERPT_HALF = 60           # characters on each side of the match in an excerpt taken from the text
STATUTE_MAX_CHARS = 300     # display cap for the referenced-articles line
# Cap on the court's headnotes (the summary of the decision, or the issues decided), which are shown whole. Over the
# 18,780 result cards of the second main run that would have carried a summary, the summaries are 609 characters at
# the median, 1,875 at p90 and 16,830 at the longest; 3,000 cuts 3.5% of them and keeps one search under 19K
# characters. The issues decided are 204 at the median and 2,676 at the longest there; one in the corpus runs to
# 18,524 (2011헌바100).
HEADNOTE_MAX_CHARS = 3000

# Judgment BM25 column weights, in the prec_cases_fts column order (case_name, content_md, summary, reference_statute).
# Unweighted, title hits lose to body frequency: on 40 title queries the title weight brings 28% more same-title
# judgments into the top 20 (208 → 266) with body-phrase recall unchanged (35/40). E.g. rank 1 for `음주운전` is
# 「도로교통법위반(음주운전)」 instead of 「공용서류손상·허위공문서작성…」.
BM25_WEIGHTS = (10.0, 1.0, 2.0, 2.0)
# The trigram match is held to those four columns. A database built before 12/16 also indexes an AI-written summary
# (generated_summary) as a fifth column; held to four, a judgment the query hits only in that summary is not found,
# and the same search runs on either database.
TRI_COLUMNS = "{case_name content_md summary reference_statute}"


def bm25_expr(table: str, weights: Sequence[float] = BM25_WEIGHTS) -> str:
    """`bm25(table, …)` with column weights, which must follow the table's column order (statute articles pass
    `statutes._ART_BM25_WEIGHTS`). No weights for a single-column index: `bm25(table)`."""
    return f"bm25({', '.join([table, *(str(float(w)) for w in weights)])})"


# ---------- direct routing by case number ----------
# prec_cases_fts does not index case_number, so a case number like "2010다89012" cannot be caught by FTS.
# The format is regular (year + case-type code + serial), so it is detected by regex and
# routed to a direct case_number lookup.
_CASE_NO_RE = re.compile(r"\d{2,4}[가-힣]{1,5}\d+")
# Case numbers in standard citation form: right after '선고' (decided) or right before '판결/결정'
# (judgment/decision). Korean legal citations take the form
# 'court + decision date + 선고 + case number + 판결/결정' (the decision date is sometimes omitted), so
# dates, court names and trailing words attach around the case number and break fullmatch. '선고/판결/결정'
# are not in the set of case-type codes (167 kinds, '다/두/노/헌마' …), so they cannot be mistaken for a code
# — a strong context → only tokens adjacent to them are safely split off (ordinary queries do not meet this
# adjacency condition and pass through).
_CASE_NO_CITED_RES = (
    re.compile(r"선고(\d{2,4}[가-힣]{1,5}\d+)"),            # '…선고 2010다89012 …'
    re.compile(r"(\d{2,4}[가-힣]{1,5}\d+)(?=판결|결정)"),   # '… 2018노1234 판결'
)


def _extract_case_number(query: str) -> str | None:
    """Routing key for direct case-number lookup (normalized case number) or None, of what was put in the
    case_number argument. Catches three forms:

    ① Standard citation form — even with court name, decision date and trailing words mixed in, as in
       '대법원 2010. 5. 26. 선고 2010다89012 판결', extract the case number right after '선고' or right before
       '판결/결정'. Embedded extraction happens only when this strong context is adjacent, so ordinary queries
       are not misread.
    ② Bare case number — the whole value is a case number, with a court in front ('대법원 2010다89012') or words
       after it ('2007다90760 전원합의체 판결') as people cite.
    ③ Anything else — the first piece of the value (between spaces and punctuation) that is a case number. The
       tool's own `case_no:` line writes joined cases as '2020고단4014, 2021고단853(병합)' and '2017두61508(본소)'
       (5.8% of the judgments in recorded results); every number of a joined case is indexed, so the first one
       finds the judgment. A piece must match whole, so '민법 제750조 제2항' holds none.
    """
    raw = (query or "").strip().replace(" ", "")
    for rx in _CASE_NO_CITED_RES:
        m = rx.search(raw)
        if m:
            return m.group(1)
    q = re.sub(r"^(대법원|헌법재판소|[가-힣]*(법원|고법|지법|지원))", "", raw)
    q = re.sub(r"(전원합의체|판결|결정|선고|사건|판례)+$", "", q)
    if _CASE_NO_RE.fullmatch(q):
        return q
    return next((t for t in re.split(r"[^0-9가-힣]+", query or "") if _CASE_NO_RE.fullmatch(t)), None)


def _case_number_ids(conn: sqlite3.Connection, cno: str, limit: int) -> list[int]:
    """Normalized case number → prec_cases ids (at most `limit`): the judgments carrying that number
    (`prec_case_numbers` has one row per number, so joined cases '2009다84608, 84615' are found by either), the
    ones filed under it alone first."""
    rows = conn.execute(
        "SELECT n.case_id FROM prec_case_numbers n JOIN prec_cases c ON c.id = n.case_id WHERE n.number = ? "
        "ORDER BY length(c.case_number), c.id LIMIT ?",
        (cno, limit),
    ).fetchall()
    return [r[0] for r in rows]


def _is_case_code(conn: sqlite3.Connection, cno: str) -> bool:
    """Whether the letters of a number-shaped word are the case code of a judgment here ('다', '고합'): it is then a
    case number, not a word of that shape ('12월31')."""
    return conn.execute("SELECT 1 FROM prec_case_numbers WHERE number GLOB ? LIMIT 1",
                        ("*[0-9]" + re.sub(r"\d", "", cno) + "[0-9]*",)).fetchone() is not None


# ---------- court_level normalization + slot-misuse hints (fail-loud) ----------
# The prec_cases.court_level DB enum has only these 4 values. If the LLM passes a court *name* such as
# '고등법원' (high court) or '지방법원' (district court), the SQL filter returns 0 rows altogether and an empty
# result goes out *silently*. Alias mapping + ignoring unknown values with a hint prevents the silent zero.
_VALID_COURT_LEVELS = ("1심", "2심", "대법원", "헌재")
_COURT_LEVEL_ALIASES = {
    "고등법원": "2심", "고법": "2심", "항소심": "2심", "2심법원": "2심",
    "지방법원": "1심", "지법": "1심", "1심법원": "1심", "단독": "1심", "1심판결": "1심",
    "대법": "대법원", "대법원판결": "대법원",
    "헌법재판소": "헌재",
}


_LEVEL_NAMES = {"대법원": "대법원", "헌재": "헌법재판소"}


def court_label(name: str | None, level: str | None, date: str | None, year: Any) -> str:
    """'대법원 2012-02-16', '서울고등법원 2심 2012-02-16': the court, its level unless the name says it, and the
    decision date — the year when the date is unknown."""
    if level and _LEVEL_NAMES.get(level) == name:
        level = None
    return " ".join(str(x) for x in (name, level, date or year) if x)


def _normalize_court_level(cl: str | None) -> tuple[str | None, str | None]:
    """court_level → (DB enum|None, note|None). Valid values/aliases map to the enum; unknown values drop
    the filter (None) and come with a note (so the search does not silently fall to 0 results)."""
    if not cl:
        return None, None
    if cl in _VALID_COURT_LEVELS:
        return cl, None
    if cl in _COURT_LEVEL_ALIASES:
        return _COURT_LEVEL_ALIASES[cl], None
    return None, f"court_level '{cl}' 은 읽지 못해 빼고 찾았습니다 — 쓸 수 있는 값: 1심/2심/대법원/헌재"


_COURT_SHORT = re.compile(r"(고|행|지|가)법(?!원)")
_COURT_FULL = {"고": "고등법원", "행": "행정법원", "지": "지방법원", "가": "가정법원"}
# The court-name filter: the given part of a name, spaces aside ('수원지방법원 성남지원' · '수원지방법원성남지원').
_COURT_MATCH = "instr(REPLACE({col}, ' ', ''), ?) > 0"


def _check_court_name(conn: sqlite3.Connection, name: str | None) -> tuple[str | None, str | None]:
    """court_name → (the part of a court name to filter by | None, note | None).

    The model's spelling is read as the corpus writes court names: short forms spelled out ('서울고법' →
    '서울고등법원'), no spaces, no seat in brackets ('부산고등법원(창원)' → '부산고등법원'). A value that is part of no
    court name drops the filter with a note, as an unknown court_level does (the filter would otherwise silently
    return 0 results)."""
    if not name:
        return None, None
    key = _COURT_SHORT.sub(lambda m: _COURT_FULL[m.group(1)], re.sub(r"\s|\(.*?\)", "", name))
    if key and conn.execute(
        f"SELECT 1 FROM prec_meta WHERE {_COURT_MATCH.format(col='court_name')} LIMIT 1", (key,)
    ).fetchone():
        return key, None
    return None, (f"court_name '{name}' 에 맞는 법원이 없어 빼고 찾았습니다 — 법원 이름의 일부를 넣습니다"
                  "(예: '수원', '서울고등')")


def _filter_sql(
    col: str,
    court_level: str | None = None,
    court_name: str | None = None,
    year_from: int | None = None,
    year_to: int | None = None,
) -> tuple[list[str], list[Any]]:
    """SQL conditions and their arguments for the court level, court name and year filters. `col` prefixes the
    column names ('c.' or ''). The year is the decision year, else the filing year."""
    cond: list[str] = []
    args: list[Any] = []
    if court_level:
        cond.append(f"{col}court_level = ?"); args.append(court_level)
    if court_name:
        cond.append(_COURT_MATCH.format(col=f"{col}court_name")); args.append(court_name)
    if year_from is not None:
        cond.append(f"COALESCE({col}decision_year, {col}case_year) >= ?"); args.append(year_from)
    if year_to is not None:
        cond.append(f"COALESCE({col}decision_year, {col}case_year) <= ?"); args.append(year_to)
    return cond, args


# ---------- rankers ----------

def _or_match(query: str) -> str:
    """Trigram OR match expression over the query's words of 3+ characters (the trigram floor), deduplicated and
    capped. OR, not FTS5's implicit AND: on long, phrase-like queries every word must match at once and nothing
    does (known-item test, N=140: AND finds 0.11, OR 1.00).

    The words are quoted (`_quoted_or`): removing punctuation leaves 'AND'/'NOT', which FTS5 would read as
    operators."""
    toks = [w for w in _query_tokens(query) if len(w) >= 3][:FTS_OR_MAX_TOKENS]
    return f"{TRI_COLUMNS} : ({_quoted_or(toks)})" if toks else ""


# Morpheme index (prec_cases_morph_fts): trigram cannot match words under 3 characters ('살인' murder, '사기' fraud),
# so a second index of Kiwi morphemes is fused in by RRF. The Kiwi instance is the one `_morph.kiwi()` shared with
# the statutes tool (each one costs about 250 MB).
_MORPH_KEEP_TAGS = ("NNG", "NNP", "NNB", "NR", "NP", "SL", "SN", "SH", "XR", "VV", "VA")


def _morphemes(query: str) -> list[str]:
    """The query's content morphemes, FTS5 operator words removed: Kiwi returns 'AND'/'OR'/'NOT' as content
    morphemes (SL), and the morpheme index holds them as rare words (high IDF) that would pull up unrelated
    English-prose judgments."""
    return [f for t in _kiwi().tokenize(query)
            if t.tag in _MORPH_KEEP_TAGS and (f := t.form.strip()) and f.upper() not in _FTS_OPERATORS]


def _morph_match(query: str) -> str:
    """Morpheme OR match expression (no length floor — covers the words trigram cannot match)."""
    return _quoted_or(list(dict.fromkeys(_morphemes(query)))[:FTS_OR_MAX_TOKENS])


def _rank(
    conn: sqlite3.Connection,
    table: str,
    weights: Sequence[float],
    match: str,
    limit: int,
    filters: dict[str, Any],
) -> list[int]:
    """BM25 ranking of one full-text index (`table`, with its column `weights`). match = `_or_match` or
    `_morph_match`.

    Filters (court level, court, year) are applied **in the SQL** — drawing the top pool first and filtering it
    afterwards would lose a sparse filter (a common keyword + '부산') entirely. Without filters there is no JOIN: an
    OR match on common words hits tens of thousands of rows, and looking each up makes the query 60 times slower
    (6 s against 0.09 s). The JOIN goes to prec_meta, the filter columns without the text (1 s, against 27 s on
    prec_cases)."""
    if not match:
        return []
    cond, args = _filter_sql("c.", **filters)
    if not cond:
        sql = f"SELECT rowid FROM {table} WHERE {table} MATCH ? ORDER BY {bm25_expr(table, weights)} LIMIT ?"
    else:
        sql = (
            f"SELECT f.rowid FROM {table} f JOIN prec_meta c ON c.id = f.rowid "
            f"WHERE {' AND '.join([f'f.{table} MATCH ?', *cond])} ORDER BY {bm25_expr(f'f.{table}', weights)} LIMIT ?"
        )
    rows = conn.execute(sql, (match, *args, limit)).fetchall()
    return [r["rowid"] for r in rows]


# The source's line breaks in summary and reference_statute ('<br/>'; '<br>' in a few tables of the text). Those
# columns are in the full-text index, so the data keeps them and the output turns them into spaces.
_BR = re.compile(r"<br/?>")


def _strip_markup(text: str | None) -> str:
    """One line of plain text: line-break tags and runs of whitespace become one space.

    Whitespace is **collapsed** too: 30% of `reference_statute` values contain line breaks (shaped like
    `[1]\\n민법 제839조의2,\\n…`), which would break the one-line-per-field output."""
    return " ".join(_BR.sub(" ", text or "").split())


def _clip(text: str, limit: int) -> str:
    """`text`, or its first `limit` characters and a trailing `…` that says it was cut."""
    return text if len(text) <= limit else text[:limit].rstrip() + "…"


# Images in the judgment text ('![](/case-img/19679/p1_1.png#w=50&px=525x81)' on its own line or mid-sentence, a few
# '<img src=…></img>'): a preview has nothing to show of them, so they are taken out before it is cut.
_IMAGE = re.compile(r"!\[[^\]\n]*\]\([^)\n]*\)\n*|<img\b[^>]*>(?:</img>)?")
# The piece left where a snippet starts or ends inside one ('…256/p2_2.png#w=19&px=252x74)', '![](/case-img/…').
_IMAGE_PIECE = re.compile(r"^…[\x21-\x7e]*[/#=&][\x21-\x7e]*\)|!\[[^\]\n]*(?:\]\([^)\n]*)?…?$")


def _drop_images(text: str) -> str:
    return _IMAGE.sub("", text)


def _fts_snippets(
    conn: sqlite3.Connection, ids: Sequence[int], match: str
) -> dict[int, tuple[str, str]]:
    """Per matched judgment: ``(excerpt, source kind)``.

    FTS's automatic column choice (-1) cannot tell the court's summary from the original text, so a summary would be
    mistaken for a direct quote of the judgment. Each column's marker is checked and the provenance is returned with
    the excerpt.
    """
    if not ids or not match:
        return {}
    ph = ",".join("?" for _ in ids)
    rows = conn.execute(
        f"""
        SELECT rowid,
               snippet(prec_cases_fts, 1, '⟦', '⟧', '…', {SNIPPET_TOKENS}) AS original_s,
               snippet(prec_cases_fts, 2, '⟦', '⟧', '…', {SNIPPET_TOKENS}) AS official_s,
               snippet(prec_cases_fts, 3, '⟦', '⟧', '…', {SNIPPET_TOKENS}) AS statute_s
        FROM prec_cases_fts
        WHERE prec_cases_fts MATCH ? AND rowid IN ({ph})
        """,
        [match, *ids],
    ).fetchall()
    out: dict[int, tuple[str, str]] = {}
    # Prefer the original judgment/decision text; failing that, official summary → referenced-articles metadata.
    columns = (
        ("original_s", "original_text_excerpt"),
        ("official_s", "official_summary_excerpt"),
        ("statute_s", "reference_statute_metadata_excerpt"),
    )
    for row in rows:
        for key, source in columns:
            raw = _IMAGE_PIECE.sub("…", _drop_images(row[key] or ""))
            if "⟦" not in raw:  # no actual query hit in this column
                continue
            clean = _strip_markup(re.sub(r"[⟦⟧]", "", raw))
            if clean:
                out[row["rowid"]] = (clean, source)
                break
    return out


# ---------- excerpt at the match point (judgments the trigram snippet missed) ----------
# The trigram snippet centers a window on the match only for 3+ characters. For 2-character words
# ('살인' murder, '부당' unjust) the snippet is empty, so the match window is cut from the text directly to show
# *why it matched* instead of the head of the summary.


def _excerpt_around(text: str, terms: Sequence[str]) -> str | None:
    """Plain-text excerpt: EXCERPT_HALF characters on each side of the first occurrence of the *longest* of terms
    found in text, the earliest of equal length (None if there is none). One-character terms ('년', '가') are
    not anchors: they hit the judgment's heading first."""
    if not text or not terms:
        return None
    clean = _drop_images(_BR.sub(" ", text))
    found = [(-len(t), i, t) for t in terms if len(t) >= 2 for i in [clean.find(t)] if i != -1]
    if not found:
        return None
    _, pos, hit = min(found)
    start = max(0, pos - EXCERPT_HALF)
    end = min(len(clean), pos + len(hit) + EXCERPT_HALF)
    seg = " ".join(clean[start:end].split())
    if start > 0:
        seg = "…" + seg
    if end < len(clean):
        seg = seg + "…"
    return seg


def _preview_terms(query: str) -> list[str]:
    """Words to excerpt and pick holdings by — trigram words (3+ chars) and morphemes (incl. 2 chars), longest
    first (longer words are more distinctive, so they match first). Operator words are dropped, so an excerpt
    never anchors on the letters 'AND'."""
    toks = [w for w in _query_tokens(query) if len(w) >= 3] + _morphemes(query)
    return sorted(set(toks), key=len, reverse=True)


def _body_excerpts(
    conn: sqlite3.Connection,
    ids: Sequence[int],
    terms: Sequence[str],
) -> dict[int, tuple[str, str]]:
    """``{id: (excerpt, source kind)}`` — a match window from the official summary → referenced articles → head of
    text, for ids the trigram snippet missed. content_md is cut at 50K."""
    if not ids or not terms:
        return {}
    ph = ",".join("?" for _ in ids)
    rows = conn.execute(
        f"""SELECT id, summary, reference_statute,
                   substr(COALESCE(content_md,''), 1, 50000) AS content_head
            FROM prec_cases WHERE id IN ({ph})""",
        list(ids),
    ).fetchall()
    out: dict[int, tuple[str, str]] = {}
    for r in rows:
        candidates = (
            (r["summary"] or "", "official_summary_excerpt"),
            (r["reference_statute"] or "", "reference_statute_metadata_excerpt"),
            (r["content_head"] or "", "original_text_excerpt"),
        )
        for text, source in candidates:
            seg = _excerpt_around(text, terms)
            if seg:
                out[r["id"]] = (seg, source)
                break
    return out


# ---------- RRF fusion ----------

def _rrf_fuse(rankings: Sequence[Sequence[int]], *, limit: int) -> list[int]:
    """Reciprocal Rank Fusion. score(d) = Σ 1/(RRF_K + rank_r(d))."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (RRF_K + rank + 1)
    ordered = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [doc_id for doc_id, _ in ordered[:limit]]


# ---------- metadata hydration + filters ----------

def _hydrate(
    conn: sqlite3.Connection,
    case_ids: Sequence[int],
    court_level: str | None,
    year_from: int | None,
    year_to: int | None,
    cap: int | None = LIMIT,
    court_name: str | None = None,
) -> list[dict[str, Any]]:
    """Hydrate metadata in case_ids order. cap=None returns everything (for issue reordering).

    court_name: the part of a court name given by _check_court_name — '부산' → '부산지방법원'·'부산고등법원'…
      (Busan District/High Court). Orthogonal to court_level (instance).
    """
    if not case_ids:
        return []
    placeholders = ",".join("?" for _ in case_ids)
    cond, args = _filter_sql("", court_level, court_name, year_from, year_to)
    where = [f"id IN ({placeholders})", *cond]

    rows = conn.execute(
        f"""
        SELECT id, case_number, case_name, court_name, court_level, decision_date,
               COALESCE(decision_year, case_year) AS year, reference_statute, holdings, summary,
               COALESCE(summary, content_md) AS display_summary,
               CASE WHEN summary IS NOT NULL THEN 'official_summary_excerpt'
                    ELSE 'original_text_excerpt'
               END AS display_summary_source
        FROM prec_cases
        WHERE {' AND '.join(where)}
        """,
        [*case_ids, *args],
    ).fetchall()

    by_id = {r["id"]: r for r in rows}
    out: list[dict[str, Any]] = []
    for cid in case_ids:
        if cid not in by_id:
            continue
        r = by_id[cid]
        full_summary = _drop_images(r["display_summary"] or "").strip()
        out.append(
            {
                "id": r["id"],
                "case_number": r["case_number"],
                "case_name": r["case_name"],
                "court_name": r["court_name"],
                "court_level": r["court_level"],
                "decision_date": r["decision_date"],
                "year": r["year"],
                "reference_statute": r["reference_statute"],
                "_full_summary": full_summary,   # internal: preview fallback
                "_full_summary_source": r["display_summary_source"],
                "_holdings": r["holdings"],      # internal: `_set_headnotes` shows the summary, else these, whole
                "_summary": r["summary"],
                "preview": "",
            }
        )
        if cap is not None and len(out) >= cap:
            break
    return out


# ---------- markdown serialization ----------

def _statute_line(text: str) -> str:
    """Referenced articles on one line, cut at STATUTE_MAX_CHARS with a trailing `…`."""
    return _clip(_strip_markup(text), STATUTE_MAX_CHARS)


# provenance of an excerpt → the kind line the model reads. The kind itself says whether the text may be quoted: a
# kind whose name contains '원문' ("original text") may be quoted, any other may not — so never put '원문' in the
# name of a non-quotable kind. Of the excerpts only `original_text_excerpt` is original text; the issues decided
# carry a kind line of their own (`holding_kind: 판시사항 원문`).
_PREVIEW_KINDS = {
    "original_text_excerpt": "원문 발췌",
    "official_summary_excerpt": "공식 요약 발췌",
    "reference_statute_metadata_excerpt": "참조조문 표기(판결 내용 아님)",
}


def _set_preview(match: dict[str, Any], text: str, source: str) -> None:
    """Always set the preview string and its provenance together, so the source cannot get lost."""
    match["preview"] = text
    match["preview_provenance"] = source


def _set_headnotes(match: dict[str, Any]) -> None:
    """The court's headnotes on the card, whole (cut at HEADNOTE_MAX_CHARS).

    A judgment that has both the issues decided and the summary of the decision gets the summary in place of the
    issues and the excerpt. The summary answers the issues item by item, so nothing is picked: picking one item by
    query words showed the item an answer went on to use 61% of the time (509 citations of the second main run).
    With the summary there, the issues add nothing an answer cites (63.8% against 63.5% of the cited passages on the
    card) and the excerpt adds 4 points for 14% more characters; the excerpt of such a judgment lies outside the
    summary half the time (facts, the lower court's reasoning). A judgment with the issues only gets all of them
    with its excerpt. A summary without issues decided (the tax authority's note) is left to the excerpt."""
    holdings = _strip_markup(match.get("_holdings"))
    summary = _strip_markup(match.get("_summary"))
    if holdings and summary:
        match["summary"] = _clip(summary, HEADNOTE_MAX_CHARS)
        match["preview"] = ""
    elif holdings:
        match["holding"] = _clip(holdings, HEADNOTE_MAX_CHARS)


def _drop_preview_internals(match: dict[str, Any]) -> None:
    match.pop("_full_summary", None)
    match.pop("_full_summary_source", None)
    match.pop("_holdings", None)
    match.pop("_summary", None)


def _format_response_md(resp: dict[str, Any]) -> str:
    """precedent_search response dict → markdown-KV string (better token efficiency)."""
    status = resp.get("status", "ok")
    lines: list[str] = [f"## status: {status}"]
    if "message" in resp:
        lines.append(f"- message: {resp['message']}")
    if resp.get("note"):
        lines.append(f"- note: {resp['note']}")
    matches = resp.get("matches") or []
    if matches:
        lines.append("## matches")
        for m in matches:
            block = [
                f"- id: {m['id']}",
                f"  url: https://lawful.crow-tit.com/cases/{m['id']}",
                f"  case_no: {m.get('case_number','')}",
                f"  case_name: {m.get('case_name','')}",
                f"  court: {court_label(m.get('court_name'), m.get('court_level'), m.get('decision_date'), m.get('year'))}",
            ]
            if m.get("reference_statute"):
                block.append(f"  statute: {_statute_line(m['reference_statute'])}")
            if m.get("holding"):
                # The court-written issues decided, marked as original text so the one quoting rule (quote only what
                # a tool marks '원문') covers them; a trailing `…` says the item was cut.
                block.append(f"  holding: {m['holding']}")
                block.append("  holding_kind: 판시사항 원문")
            if m.get("summary"):
                # The summary of the decision is the court reporter's text, not the judgment's: its kind has no '원문'.
                block.append(f"  summary: {m['summary']}")
                block.append("  summary_kind: 공식 요약(판결요지)")
            if m.get("preview"):
                block.append(f"  preview: {m['preview']}")
                block.append(f"  preview_kind: {_PREVIEW_KINDS[m['preview_provenance']]}")   # set by _set_preview
            lines.append("\n".join(block))
    elif status == "ok":
        lines.append("## matches: (없음)")
    return "\n".join(lines)


# ---------- issue reordering (Jev) ----------
# The candidate pool found by query (LIMIT×OVERSAMPLE) is reordered against issue (the legal question the
# search is meant to answer). For each judgment, Jev (TypeSafe, via OpenRouter) is asked "did this judgment
# directly decide that question?", and LIMIT judgments come out in order of that probability. Without an issue,
# this stage does not exist.
#
# Measured offline with release 1.14 (see JEV_MODEL for 1.16) on 855 KCL bar-exam statements over the same 35
# candidates: top-7 hit rate BM25 75.0% → 82.5%, rank 1 44.4% → 52.9%. Given the query keywords instead, the same
# Jev gets 77.2%, indistinguishable from chance — the effect comes from **the question sentence**, not the reranker
# (bge and Qwen3 rerankers reach the same level when given the issue). 12% of the answers lie outside the candidate
# pool, which this stage cannot rescue — finding judgments is still the query's job.
#
# ⚠ Do not cut by a threshold — always LIMIT results. Cutting saves characters (−32% at threshold 0.5), but
#   the damage when the issue is misjudged grows, and there is no instrumentation to see it.
# ⚠ Do not mix with the BM25 rank (RRF). The overall hit rate is similar at 81.9%, but on fact-pattern items
#   it cuts the gain from 74.3% → 68.6%.
# ⚠ fail-open — if any key absence, error or timeout occurs, that search keeps BM25 order.
#
# Jev is given the issue sentence and, on a second line, the query words (`_sought`). The issue leaves out parties,
# dates and amounts; the query carries the charge and fact words. Measured on the stored candidates of 381 KCL-Essay
# searches whose pool held a gold precedent (546 pairs, same cards, only this text changed): gold in the top 7 with
# the issue alone 54.6%, with issue + query 58.1% (only one side right: 11 vs 30, McNemar p = 0.004).
USE_JEV = os.environ.get("USE_JEV", "1") == "1"   # when off, BM25 order even if issue is given (read at import)
JEV_URL = "https://openrouter.ai/api/alpha/decisions"
# Pin the release down to the date — it is an alpha endpoint, so a new release changes the scores. The other
# figures in this section were measured on 1.14 (typesafe/jev-1.14-20261014). 1.16 was then measured against it in
# one run, the same requests alternating between the two: top 7 the same (855 statements 82.5% → 82.1%, only one
# side right 17 vs 14; 546 essay pairs 56.2% → 55.7%, 30 vs 27), ranks 1–3 moved both ways (statements rank 1
# 53.3% → 56.0%, essay top 3 39.6% → 35.7%), as fast (search median 0.25 s → 0.29 s, none over 1.5 s), at the same
# standard price (half until 2026-12-31, an introductory rate).
JEV_MODEL = "typesafe/jev-1.16-20261216"
# One search takes as long as the slowest of its parallel requests. Measured (2,988 searches): median 0.47 s,
# p99 1.22 s, max 1.91 s, and 0.3% of searches exceeded 1.5 s. A value that is not hit normally and sends the
# search back to BM25 only when upstream slows down.
JEV_BUDGET_S = 1.5
# Cap on Jev requests in flight at once. One search sends as many requests as it has candidates, so this is
# 3–4 searches' worth. Beyond it, requests queue, hit the budget and fall back to BM25 — the value keeps
# threads from multiplying under load.
JEV_MAX_INFLIGHT = 128
# The code checks only the length cap (what to write is the docstring's business). Measured issues: median
# 61 chars, max 121.
ISSUE_MAX_CHARS = 300
# Both questions are exactly the measured request (whether sending one question alone gives the same
# probabilities was not measured). Order is set by the three-way (`세갈래`) question's `관련_판단` ("directly
# decided") probability. At a fixed 7 results, the yes/no question hits the same (82.5 vs 82.6%), and should a
# threshold ever be revisited, the three-way one is the one that cuts evenly between 0.3 and 0.5.
_JEV_QUESTIONS = {
    "기본": {
        "type": "noul",
        "instructions": "`판례`는 `찾는_내용`과 관련 있는 판례인가?",
        "criteria": {"true": "찾는 내용과 관련 있는 판례", "false": "찾는 내용과 관련 없는 판례"},
    },
    "세갈래": {
        "type": "choice",
        "instructions": "`판례`는 `찾는_내용`과 어떤 관계인가?",
        "criteria": {
            "관련_판단": "`찾는_내용`의 법적 쟁점을 직접 판단한 판례",
            "다른_쟁점": "같은 법 분야이지만 다른 쟁점을 판단한 판례",
            "무관": "`찾는_내용`과 관련 없는 판례",
        },
    },
}

_log = logging.getLogger(__name__)


@functools.cache
def _jev_pool() -> tuple[httpx.Client, ThreadPoolExecutor]:
    """One set per process — the number of concurrent Jev requests is bounded here. Connections are reused
    only by searches that follow within 5 seconds (httpx default keepalive); one search's requests open their
    connections side by side, which adds only tens of ms (HTTP/2 on one connection is no faster)."""
    limits = httpx.Limits(max_connections=JEV_MAX_INFLIGHT, max_keepalive_connections=JEV_MAX_INFLIGHT)
    return (
        httpx.Client(timeout=JEV_BUDGET_S, limits=limits),
        ThreadPoolExecutor(max_workers=JEV_MAX_INFLIGHT, thread_name_prefix="jev"),
    )


def _jev_card(match: dict[str, Any]) -> str:
    """The judgment text sent to Jev = exactly the result block the model receives. Sending only the issues decided
    would score lower-court judgments, which have none, on their case name alone.

    The reordering was measured on the earlier card (one item of the issues decided, cut at 300 characters, and the
    excerpt). On this card it ranks the same: over the stored candidates of 381 KCL-Essay searches (546 gold pairs),
    gold precedent in the top 7 58.1% → 56.4% (only one side right: 62 vs 53, McNemar p = 0.46), in the top 3
    34.4% → 38.3% (p = 0.07); requests take as long (median 0.36 s, none over 1 s) and a search costs about 20% more."""
    return "\n".join(_format_response_md({"status": "ok", "matches": [match]}).splitlines()[2:])


def _jev_relevance(client: httpx.Client, key: str, issue: str, card: str, record: dict[str, Any]) -> float:
    """p(관련_판단) for one card; `record` (a telemetry event) gets the request, the response and the time."""
    body = {"model": JEV_MODEL, "state": {"찾는_내용": issue, "판례": card}, "questions": _JEV_QUESTIONS}
    start = time.monotonic()
    record.update(status="started", request=body)
    try:
        resp = client.post(JEV_URL, headers={"Authorization": f"Bearer {key}"}, json=body)
        resp.raise_for_status()
        data = resp.json()
        score = float(data["answers"]["세갈래"]["probabilities"]["관련_판단"])
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        fee = usage.get("cost", data.get("cost"))
        fee = fee if type(fee) in (int, float) and 0 <= fee < float("inf") else None
        record.update(status="ok", response=data, reported_cost_usd=fee)
        return score
    except Exception as exc:
        record.update(status="error", error=type(exc).__name__)
        raise
    finally:
        record["seconds"] = round(time.monotonic() - start, 4)


def _jev_scores(issue: str, cards: Sequence[str]) -> tuple[list[float] | None, str]:
    """Per card, p(관련_판단) and a one-word outcome. If any is missing, returns without scores (fail-open)."""
    key = (os.environ.get("OPENROUTER_API_KEY") or "").strip()
    if not key:
        return None, "no-key"
    client, pool = _jev_pool()
    events = [telemetry.emit({"kind": "jev_request", "model": JEV_MODEL, "endpoint": JEV_URL,
                              "status": "queued", "reported_cost_usd": None}) for _ in cards]
    futures = [pool.submit(_jev_relevance, client, key, issue, card, event) for card, event in zip(cards, events, strict=True)]
    # A single failure already settles the search on BM25 order, so the rest are not waited for.
    done, pending = wait(futures, timeout=JEV_BUDGET_S, return_when=FIRST_EXCEPTION)
    for f, event in zip(futures, events, strict=True):
        if f in pending and f.cancel():
            event["status"] = "cancelled_before_request"
    # Whether it is a status code or the response shape, only that search falls back to BM25.
    e = next((f.exception() for f in done if f.exception()), None)
    if e is not None:
        status = getattr(getattr(e, "response", None), "status_code", None)
        return None, f"error:{type(e).__name__}" + (f":{status}" if status else "")
    if pending:
        return None, "timeout"
    return [f.result() for f in futures], "ok"


def _sought(issue: str, query: str) -> str:
    """What Jev is asked about: the issue sentence, then the query words on their own line."""
    return f"{issue}\n검색어: {query}"


def _order_by_issue(issue: str, matches: list[dict[str, Any]]) -> list[dict[str, Any]] | None:
    """matches (BM25 order) → by relevance to issue (the text from `_sought`); None when the scores did not arrive
    (no key, an error, the time budget) and the search keeps BM25 order. Ties keep BM25 order.

    The log records only outcome, count and time — the issue sentence is never written."""
    t0 = time.monotonic()
    scores, outcome = _jev_scores(issue, [_jev_card(m) for m in matches])
    telemetry.emit({"kind": "jev_rerank", "model": JEV_MODEL, "candidates": len(matches),
                    "outcome": outcome, "fallback": scores is None,
                    "seconds": round(time.monotonic() - t0, 4)})
    _log.info("[issue-rerank] %s n=%d %.0fms", outcome, len(matches), (time.monotonic() - t0) * 1000)
    if scores is None:
        return None
    order = sorted(range(len(matches)), key=lambda i: (-scores[i], i))
    return [matches[i] for i in order]


# ---------- public tool ----------

def precedent_search(
    ctx: RunContext[HarnessDeps],
    query: str | None = None,
    issue: str | None = None,
    case_number: str | None = None,
    court_level: str | None = None,
    court_name: str | None = None,
    year_from: int | None = None,
    year_to: int | None = None,
) -> str:
    """판례 검색 — 낱말이나 사건번호로 판례(대법원·하급심·헌법재판소)를 찾아 최대 7건을 돌려줍니다.

    - query(낱말 검색)나 case_number(사건번호 조회) 중 하나는 꼭 넣습니다.
    - issue에 이 검색으로 답하려는 법적 질문을 한 문장으로 주면, 그 질문을 직접 판단한 판례가 앞에 옵니다.
    - 결과의 참조조문(statute)은 그 판결 선고 당시의 조문 번호입니다. 판결요지(summary)가 있는 판결은 판결요지가 오고,
      그 밖의 판결은 판시사항(holding, 있을 때)과 검색어가 든 본문 발췌(preview)가 옵니다.
    - 판결의 판단 이유나 요건은 결과의 id로 precedent_dive를 불러 판결문 원문으로 확인합니다.

    Args:
      query: 사실관계·쟁점·죄명의 핵심 낱말 여러 개(사건번호 제외).
      issue: 결과 순서를 정할 법적 질문 한 문장(당사자·날짜·금액은 빼고).
      case_number: 사건번호(예: "2010다89012").
      court_level: '1심' | '2심' | '대법원' | '헌재'.
      court_name: 법원 이름 일부(예: "부산", "특허법원").
      year_from: 선고 연도 범위 시작(선고일이 없으면 접수 연도).
      year_to: 선고 연도 범위 끝.
    """
    query = coerce_str(query)
    issue = (coerce_str(issue) or "")[:ISSUE_MAX_CHARS].strip()
    case_number = coerce_str(case_number)
    # A query that is nothing but a case number is looked up as one first (the full-text index does not hold case
    # numbers). It stays the query: a word of that shape ('12월31' — no judgment has such a case code) is searched
    # as words, and the note says the results are not that case.
    if query and not case_number and _CASE_NO_RE.fullmatch(query):
        case_number = query
    court_level = coerce_str(court_level)
    court_level, court_level_note = _normalize_court_level(court_level)
    court_name = coerce_str(court_name)
    year_from = coerce_int(year_from)
    year_to = coerce_int(year_to)

    # Cross-required/minimum-length checks fail loud before opening the 14GB DB. The case-number string is
    # normalized here too, so a valid case_number takes the exact-lookup path even when a short query comes
    # with it.
    cno = _extract_case_number(case_number) if case_number else None
    # A case_number that holds no readable number ('2016두') is said so, instead of telling the model to put the
    # number in case_number.
    unread = f"case_number '{case_number}' 에서 사건번호를 읽지 못했습니다(예: 2010다89012)" if case_number and not cno else None
    if not cno and not query:
        return _format_response_md({
            "status": "error",
            "message": (
                f"{unread} — 번호를 고치거나 query(낱말)로 검색하세요." if unread else
                "query(낱말)나 case_number(사건번호) 중 하나는 필요합니다."
            ),
            "matches": [],
        })
    if not cno and query and len(query) < 2:
        return _format_response_md({
            "status": "error",
            "message": (
                f"query 길이 {len(query)}자 — 2자 이상 필요. "
                "낱말 여러 개(예: '사기 피해 1억')로 다시 부르세요."
            ),
            "matches": [],
        })

    conn = open_db()
    try:
        court_name, court_name_note = _check_court_name(conn, court_name)
        # Direct case-number lookup (FTS cannot catch it — case_number is not indexed). The number comes from the
        # case_number argument, in any of the forms `_extract_case_number` reads, or from a query that is nothing
        # but a case number (moved above); no case number is taken out of a query that has other words.
        cno_miss = None
        if cno:
            ids = _case_number_ids(conn, cno, LIMIT)
            matches = _hydrate(
                conn, ids, court_level, year_from, year_to,
                cap=LIMIT, court_name=court_name,
            )
            if matches:
                for m in matches:
                    _set_preview(
                        m,
                        _clip(_strip_markup(m["_full_summary"]), PREVIEW_FALLBACK_CHARS),
                        m["_full_summary_source"],
                    )
                    _set_headnotes(m)
                    _drop_preview_internals(m)
                resp = {"status": "ok", "matches": matches}
                notes = [n for n in (court_level_note, court_name_note) if n]
                if notes:
                    resp["note"] = " / ".join(notes)
                return _format_response_md(resp)
            # There are two reasons for not finding it — they are written out separately so the model does not
            # conclude 'no such judgment exists'. The number may exist but be excluded by the court level /
            # court name / year conditions (e.g. a district court given for an appeal). If the number does not
            # exist at all, it is a wrong number or a judgment not in the corpus.
            cno_miss = (
                f"사건번호 '{case_number}' 판례는 있으나 지정한 심급·법원·연도 조건에 맞지 않습니다"
                if ids else
                f"사건번호 '{case_number}' 에 해당하는 판례를 찾지 못했습니다"
                "(번호가 틀렸거나 이 DB에 수록되지 않은 판결)"
            )
            # No words, or the number alone and it is a case number: not searched as words, which would bring the
            # judgments that cite the number.
            if not query or (query == case_number and (ids or _is_case_code(conn, cno))):
                return _format_response_md({
                    "status": "ok",
                    "message": cno_miss + (
                        ". 조건을 빼고 다시 부르세요." if ids else
                        ". 사건번호를 확인하거나 낱말(query)로 다시 찾으세요."
                    ),
                    "matches": [],
                })
            # Otherwise (query present), fall back to the keyword search below (in case of format differences or
            # typos). The note says that those results are not the requested case — without it, the first result
            # would be read as that case.

        # ----- keyword search (query required) -----
        # Without a cno, query presence and minimum length were already validated before opening the DB.
        pool_size = LIMIT * OVERSAMPLE
        tri_match = _or_match(query)       # trigram: 3+ char partial matching, typo-tolerant
        morph_match = _morph_match(query)  # morpheme: word level (incl. 2-char '살인'·'사기')
        # Ordering is by relevance (BM25) alone; the filters apply inside both rankings (see `_rank`).
        filters = dict(court_level=court_level, court_name=court_name, year_from=year_from, year_to=year_to)
        tri_ids = _rank(conn, "prec_cases_fts", BM25_WEIGHTS, tri_match, pool_size, filters)
        # The morpheme index has one column, so it has no column weights.
        morph_ids = _rank(conn, "prec_cases_morph_fts", (), morph_match, pool_size, filters)
        # RRF-fuse the two rankings, trigram and text morpheme.
        rankings = [r for r in (tri_ids, morph_ids) if r]
        ids = _rrf_fuse(rankings, limit=pool_size) if rankings else []
        # With an issue, build cards for the whole pool, reorder, then cut to LIMIT (the "issue reordering"
        # section). The pool is already filtered (inside both rankings), so the cards are read without conditions.
        reorder = bool(issue) and USE_JEV
        matches = _hydrate(conn, ids, None, None, None, cap=None if reorder else LIMIT) if ids else []
        # Excerpts prefer the trigram snippet (the matched phrase); morpheme-only matches fall back to the
        # head of the summary.
        snips = _fts_snippets(conn, [m["id"] for m in matches], tri_match) if (matches and tri_match) else {}
        # For trigram snippet misses (2-char morpheme-only), the match window is excerpted from the text
        # directly to show the LLM *why it matched* (instead of the head of the summary). Only the missed
        # ids are fetched, in one batch.
        missed = [m["id"] for m in matches if m["id"] not in snips]
        terms = _preview_terms(query)
        excerpts = _body_excerpts(conn, missed, terms) if missed else {}
        for m in matches:
            preview = snips.get(m["id"]) or excerpts.get(m["id"])
            if preview:
                text, source = preview
            else:
                text = _clip(_strip_markup(m["_full_summary"]), PREVIEW_FALLBACK_CHARS)
                source = m["_full_summary_source"]
            _set_preview(m, text, source)
            _set_headnotes(m)
            _drop_preview_internals(m)
        # The description promises the judgments deciding the issue first, so a reordering that failed is said.
        issue_note = None
        if reorder and len(matches) > 1:
            ordered = _order_by_issue(_sought(issue, query), matches)
            if ordered is None:
                issue_note = "issue 로 순서를 정하지 못했습니다 — 아래는 query 의 낱말로만 정한 순서입니다"
            else:
                matches = ordered
        resp = {"status": "ok", "matches": matches[:LIMIT]}
        # No result under a condition names the conditions, as the case-number lookup does.
        if not matches and any(v is not None for v in filters.values()):
            resp["message"] = ("지정한 심급·법원·연도 조건에 맞는 판례 가운데 query 의 낱말이 든 것이 없습니다. "
                               "조건을 빼거나 낱말을 바꿔 다시 부르세요.")
        # fail-loud notes: invalid court_level or court_name (filter ignored) · a case-number lookup that missed ·
        # a reordering that failed.
        notes = [court_level_note, court_name_note, unread and f"{unread} — 빼고 query 로만 찾았습니다"]
        if cno_miss:
            notes.append(f"{cno_miss} — 아래는 query 의 낱말로 찾은 판례입니다" if matches else cno_miss)
        notes.append(issue_note)
        notes = [n for n in notes if n]
        if notes:
            resp["note"] = " / ".join(notes)
        return _format_response_md(resp)
    finally:
        conn.close()
