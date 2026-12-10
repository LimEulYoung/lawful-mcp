"""Read tool arguments an LLM sent in another form than the schema's.

Two places, and not every tool uses both:
  - before validation (`fold_str`, `OptStrArg`): the sentencing tools fold a list, number or object sent for a string
    argument (`query`, `offense_date`) into a string, so the call is answered instead of going back as a schema error.
    The precedent and statute tools declare plain types: a list sent for their string arguments
    (`court_level=["대법원"]`) fails validation and the model gets pydantic's error, before any function here runs.
  - at tool-function entry (`coerce_str`, `coerce_int`, `coerce_list`): what passed validation, or came from a direct
    caller that skips it (tests, replays), is normalized once — null words ('None', 'null') to None, an array
    wrapped in a JSON string to a list. None stays None. Each coercion writes one warning line to stderr.
Dates are read in one place (`to_iso_date`).
"""
from __future__ import annotations

import json
import re
import sys
from datetime import date
from typing import Annotated, Any

from pydantic import BeforeValidator


def _warn(arg: Any, target: str) -> None:
    print(f"[coerce] WARN: tool arg type-violated → {target} (got {type(arg).__name__}: {arg!r:.80s})",
          file=sys.stderr)


# Strings an LLM sends when it means null ('None', 'null' …) read as None, not as a value to look up.
_STR_NULL_TOKENS = frozenset({"none", "null", "nil", "undefined", "n/a", "na"})


def coerce_str(v: Any) -> str | None:
    if v is None:
        return None
    if isinstance(v, str):
        s = v.strip()
        if not s or s.lower() in _STR_NULL_TOKENS:
            return None
        return s
    if isinstance(v, (list, tuple)):
        _warn(v, "str")
        return ", ".join(str(x) for x in v) if v else None
    _warn(v, "str")
    return str(v)


def coerce_int(v: Any) -> int | None:
    if v is None:
        return None
    if isinstance(v, int) and not isinstance(v, bool):
        return v
    if isinstance(v, float):
        _warn(v, "int")
        return int(v)
    if isinstance(v, str):
        s = v.strip()
        if s.isdigit() or (s.startswith("-") and s[1:].isdigit()):
            _warn(v, "int")
            return int(s)
        # An array wrapped in a JSON string ('[2]') reads as the array [2] (some models send arrays this way).
        if s.startswith("["):
            try:
                parsed = json.loads(s)
            except (ValueError, RecursionError):
                parsed = None
            if isinstance(parsed, list):
                _warn(v, "int")
                return coerce_int(parsed[0]) if parsed else None
        _warn(v, "int")
        return None
    if isinstance(v, (list, tuple)) and v:
        _warn(v, "int")
        return coerce_int(v[0])
    _warn(v, "int")
    return None


def coerce_list(v: Any) -> list | None:
    """Guard against the LLM double-encoding an array argument as a JSON string ('["15"]' / '[{...}]') or sending
    a scalar where an array goes. Tool functions accept a wide type and normalize with this at entry.
    list/tuple → list · JSON array string → parsed list · any other scalar/string → one-element list ·
    None/empty/null token → None."""
    if v is None:
        return None
    if isinstance(v, list):
        return v
    if isinstance(v, tuple):
        return list(v)
    if isinstance(v, str):
        s = v.strip()
        if not s or s.lower() in _STR_NULL_TOKENS:
            return None
        if s[0] == "[":
            try:
                parsed = json.loads(s)
            except Exception:
                parsed = None
            if isinstance(parsed, list):
                _warn(v, "list")
                return parsed
            # An unquoted array such as '[9의2, 10, 16]' is not JSON: split it on commas.
            inner = s.strip("[] ")
            if "," in inner and "{" not in inner:
                _warn(v, "list")
                return [t.strip().strip("'\"") for t in inner.split(",") if t.strip()]
        _warn(v, "list")
        return [s]
    _warn(v, "list")
    return [v]


def _read_date(s: str | None) -> tuple[str, bool] | None:
    """A date as ('YYYYMMDD', whether it gave the year and month only), or None when it cannot be read."""
    if not s:
        return None
    # A judgment's 「2017. 8. 5. 14:00경」 and an ISO time: the day only.
    s = re.sub(r'(?:T|\s)\s*\d{1,2}\s*(?:(?::\s*\d{2}){1,2}|시(?:\s*\d{1,2}\s*분)?)\D*$', '',
               str(s).strip().removesuffix('경'))
    s = s.strip().replace('년', '.').replace('월', '.').replace('일', '')
    s = s.replace('-', '.').replace('/', '.').rstrip('. ')
    month_only = False
    if '.' in s:
        parts = s.split('.')
        month_only = len(parts) == 2   # 「2017. 8.」: the facts give no day
        if len(parts) not in (2, 3):
            return None
        try:
            y, m, d = (int(p) for p in (parts + ['1'])[:3])
        except ValueError:
            return None
    else:
        digits = ''.join(ch for ch in s if ch.isdigit())
        if len(digits) != 8:
            return None
        y, m, d = int(digits[:4]), int(digits[4:6]), int(digits[6:])
    try:   # 「17.8.5」 is not the year 17, and 2017.13.1 is no day
        date(y, m, d)
    except ValueError:
        return None
    return (f'{y:04d}{m:02d}{d:02d}', month_only) if y >= 1900 else None


def to_iso_date(s: str | None) -> str | None:
    """'2013-7-30' / '2013.7.30' / '2013. 7. 30.' / '2013년 7월 30일' / '20130730' → '20130730'. A year and month
    only ('2017.8.', '2017년 8월') is the 1st of that month (`year_month_only` tells, so the caller can say so): read
    as no date it would get today's law, which differs more often than the month's first day does. Invalid input —
    a year alone, words — → None. The one place an LLM-supplied date becomes the form the tools use."""
    read = _read_date(s)
    return read[0] if read else None


def year_month_only(s: str | None) -> bool:
    """True for a date `to_iso_date` read as the 1st because it gave the year and month only."""
    read = _read_date(s)
    return bool(read and read[1])


BAD_DATE_MESSAGE = ("offense_date 를 날짜로 읽지 못했습니다 — '2013.7.30' 또는 '20130730' 형식(일을 모르면 연·월 "
                    "'2013.7.', 기간이면 시작일, 연도만 알면 그 해 1월 '2013.1.')으로 다시 부르세요.")


def unreadable_date(v: Any) -> bool:
    """True when a date argument was given but `to_iso_date` cannot read it (the tools then say so instead of
    answering for today)."""
    s = coerce_str(v)
    return bool(s) and to_iso_date(s) is None


def fold_str(v: object) -> object:
    """If a list, number or object arrives for a string argument, fold it into a string **before validation**
    instead of failing the call: a list becomes its element (several are comma-joined), a number str, a dict JSON.
    None and strings are left untouched."""
    def text(x: object) -> str:
        if isinstance(x, str):
            return x
        if isinstance(x, (dict, list, tuple)):
            return json.dumps(x, ensure_ascii=False)
        return str(x)
    if isinstance(v, (list, tuple)):
        items = [x for x in v if x is not None]
        if not items:
            return None
        return text(items[0]) if len(items) == 1 else ", ".join(text(x) for x in items)
    if v is None or isinstance(v, str):
        return v
    return text(v)


# A nullable string argument (offense_date) goes out as `anyOf[string, null]`. A schema that also allows an array
# draws arrays such as `[1]` and `[{"start": …}]` from models; whatever still arrives is folded above.
OptStrArg = Annotated[str | None, BeforeValidator(fold_str)]
