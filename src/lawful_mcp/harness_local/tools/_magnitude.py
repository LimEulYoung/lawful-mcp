"""Sizes read from a case's text — the amount taken, the blood alcohol level, the treatment period of an injury — and
the bands that split the actual-sentence statistics by them (sentence_statistics). The same readers serve the
judgments' noted size (sentencing data v2 `magnitude`) and the sentencing test bed's facts.

Band edges follow the sentencing guidelines and the statute. Amounts: the amounts in the type criteria of the charge's
guideline (fraud and embezzlement 100 million, 500 million, 5 billion, 30 billion won; bribery 10, 30, 50, 100,
500 million; …), and where its first type reaches 100 million won or more that type is cut again at 10 million,
50 million and 100 million (most cases fall there); a charge without an amount guideline uses AMOUNT_EDGES. Drunk
driving by the statute's levels from 2019 (0.03–0.08%, 0.08–0.2%, 0.2% and over); an injury by its treatment period
(about two weeks or less — the guidelines' slight injury —, four weeks, eight weeks).
"""
from __future__ import annotations

import re

GROUP = {"조": 10**12, "억": 10**8, "만": 10**4}  # each multiplies the four-digit group before it
SUB = {"천": 1000, "백": 100}  # inside a group: 「5천500만」 = 5,500만, 「1천2백만」 = 1,200만
MONEY = re.compile(r"(?:\d[\d,]*(?:\.\d+)?\s*(?:조|억|천만|백만|만|천|백)?\s*)+원")
TOKEN = re.compile(r"\d[\d,]*(?:\.\d+)?|[조억만천백]")
ABOUT = re.compile(r"(?<=[\d조억만천백])\s*여(?=\s*(?:조|억|천만|백만|만|천|백|원))")  # 「1억여 원」, 「8,000여만 원」
TOTAL = re.compile(r"(?:합계|총액|총|도합|모두)\s*(?:(?:금액|약|금)\s*)*$")  # 「합계 금 3,000만 원」
FINE = re.compile(r"벌금\s*(?:형\s*)?$")  # a fine in a prior record, not money taken
# received or taken — not money paid back (돌려받·반환받) or a sentence received (선고받)
TAKEN = re.compile(r"^[^./]{0,25}?(?:(?<!돌려)(?<!반환)(?<!선고)받|편취|취득|가로|챙기|빼앗|송금하게|이체하게|입금하게)")
BAC = re.compile(r"혈중\s*알(?:코올|콜)\s*농도\s*(?:는|가|은|이|:)?\s*(?:약\s*)?(\d+\.\s*\d+)\s*(?:%|％|퍼센트)")
TREATMENT = re.compile(r"(\d+)\s*(주|일|개월|달)\s*(?:일)?\s*(?:간|동안|상당)?\s*(?:이상)?\s*의?\s*(?:입원\s*)?치료"
                       r"|(?:전치|요치)\s*(?:약\s*)?(\d+)\s*(주|일|개월|달)")  # 「전치 3주의 상해」
DAYS = {"주": 7, "일": 1, "개월": 30, "달": 30}


def _won(span: str) -> int:
    """「1억 2,000만」, 「5천500만」, 「35,000,000」 → won."""
    total = group = 0.0
    num = None
    for t in TOKEN.findall(span):
        if t[0].isdigit():
            num = float(t.replace(",", ""))
        elif t in SUB:
            group += (1 if num is None else num) * SUB[t]
            num = None
        else:
            total += (group + (num or 0)) * GROUP[t]
            group, num = 0.0, None
    return int(total + group + (num or 0))


def amount_won(text: str) -> int | None:
    """The amount taken. A judgment's noted size lists its counts with " / "; each part counts the largest total it
    names (합계·총), else the sum of the amounts it says were received or taken, and the parts are added. Failing
    both, the largest amount named."""
    text = ABOUT.sub("", text or "")
    taken = sum(_taken(part) for part in text.split(" / "))
    if taken:
        return taken
    amounts = [v for _s, _e, v in _amounts(text)]
    return max(amounts) if amounts else None


def _amounts(text: str) -> list[tuple[int, int, int]]:
    """(start, end, won) of the amounts named, leaving out fines (a prior record's sentence)."""
    found = [(m.start(), m.end(), _won(m.group())) for m in MONEY.finditer(text)]
    return [f for f in found if f[2] > 0 and not FINE.search(text[max(0, f[0] - 8):f[0]])]


def _taken(part: str) -> int:
    found = _amounts(part)
    totals = [v for s, _e, v in found if TOTAL.search(part[max(0, s - 8):s])]
    if totals:
        return max(totals)
    # the verb right after an amount, before the next amount begins
    ends = [s for s, _e, _v in found[1:]] + [len(part)]
    return sum(v for (_s, e, v), nxt in zip(found, ends) if TAKEN.search(part[e:min(e + 30, nxt)]))


def blood_alcohol(text: str) -> float | None:
    found = [float(re.sub(r"\s", "", x)) for x in BAC.findall(text or "")]
    return max(found) if found else None


def treatment_days(text: str) -> int | None:
    found = [int(n or m) * DAYS[u or v] for n, u, m, v in TREATMENT.findall(text or "")]
    return max(found) if found else None


AMOUNT_EDGES = (10**7, 5 * 10**7, 10**8, 5 * 10**8, 5 * 10**9)
FIRST_TYPE_CUTS = (10**7, 5 * 10**7, 10**8)


def amount_edges(criteria: list[str]) -> tuple[int, ...]:
    """Band edges for amounts from a guideline's type criteria ('1,000만 원 이상, 3,000만 원 미만', …)."""
    edges = sorted({_won(m.group()) for c in criteria for m in MONEY.finditer(ABOUT.sub("", c))} - {0})
    if not edges:
        return AMOUNT_EDGES
    return tuple(sorted({*edges, *(e for e in FIRST_TYPE_CUTS if e < edges[0])})) if edges[0] >= 10**8 else tuple(edges)


def _eok(won: float) -> str:
    """'5억', '3천만', '500만' — the largest of the three units the amount reaches."""
    unit, name = next(((u, n) for u, n in ((10**8, "억"), (10**7, "천만")) if won >= u), (10**4, "만"))
    return f"{won / unit:g}{name}"


# factor → (reader, band edges, unit label, how a band is written)
FACTORS = {
    "amount_won": (amount_won, AMOUNT_EDGES, "금액",
                   lambda lo, hi: f"{_eok(lo)} 원 이상 {_eok(hi)} 원 미만" if lo and hi else
                   (f"{_eok(hi)} 원 미만" if hi else f"{_eok(lo)} 원 이상")),
    "blood_alcohol": (blood_alcohol, (0.08, 0.2), "혈중알코올농도",
                      lambda lo, hi: f"{lo:g}% 이상 {hi:g}% 미만" if lo and hi else
                      (f"{hi:g}% 미만" if hi else f"{lo:g}% 이상")),
    "treatment_days": (treatment_days, (14, 28, 56), "치료 기간",
                       lambda lo, hi: f"{lo + 1}~{hi}일" if lo and hi else
                       (f"{hi}일 이하" if hi else f"{lo + 1}일 이상")),
}


def band(factor: str, value: float, edges: tuple | None = None) -> int:
    """Index of the band that holds `value` (0 = below the first edge). Treatment periods include the edge."""
    edges = edges or FACTORS[factor][1]
    if factor == "treatment_days":
        return sum(value > e for e in edges)
    return sum(value >= e for e in edges)


def band_label(factor: str, lo: int, hi: int, edges: tuple | None = None) -> str:
    """Bands lo..hi (inclusive) as words."""
    edges = edges or FACTORS[factor][1]
    low = edges[lo - 1] if lo > 0 else None
    high = edges[hi] if hi < len(edges) else None
    return f"{FACTORS[factor][2]} {FACTORS[factor][3](low, high)}"
