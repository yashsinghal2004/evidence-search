"""Quantities with units, and what they measure.

A claim number is only supported if the evidence has the SAME value, in a compatible unit (with
explicit conversions inside one dimension), attached to a similar outcome. "12 seconds" is not
"12 milliseconds", "30%" is not "30 classrooms", and "5 percentage points" is not "5%".
Ambiguity fails closed: the claim is withheld, never guessed."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .textnorm import DOWN, STOP, UP, content, stem, tokens

_CHANGE = frozenset(stem(w) for w in UP | DOWN) | {"change", "changed", "by", "within"}

# unit -> (dimension, factor to the dimension's base unit). month/year do not convert to days.
UNITS: dict[str, tuple[str, float]] = {}


def _add(names: str, dim: str, factor: float) -> None:
    for n in names.split():
        UNITS[n] = (dim, factor)


_add("ms msec msecs millisecond milliseconds", "time", 0.001)
_add("s sec secs second seconds", "time", 1.0)
_add("min mins minute minutes", "time", 60.0)
_add("h hr hrs hour hours", "time", 3600.0)
_add("day days", "time", 86400.0)
_add("week weeks", "time", 604800.0)
_add("month months", "month", 1.0)
_add("year years", "year", 1.0)
_add("mcg ug µg microgram micrograms", "mass", 0.001)
_add("mg milligram milligrams", "mass", 1.0)
_add("g gram grams", "mass", 1000.0)
_add("kg kilogram kilograms", "mass", 1e6)
_add("mm millimeter millimeters millimetre millimetres", "length", 1.0)
_add("cm centimeter centimeters centimetre centimetres", "length", 10.0)
_add("meter meters metre metres", "length", 1000.0)
_add("km kilometer kilometers", "length", 1e6)
_add("mmhg", "mmhg", 1.0)
_add("percent %", "percent", 1.0)
_add("kcal", "energy", 1.0)

WORD_NUM = {
    w: i
    for i, w in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve".split()
    )
}
WORD_NUM.update(twenty=20, thirty=30, forty=40, fifty=50, hundred=100)

_NUM = re.compile(
    r"(?<![\w.])(\d+(?:,\d{3})*(?:\.\d+)?|"
    + "|".join(WORD_NUM)
    + r")(\s*%|\s+per\s+cent\b|\s*[A-Za-zµ]+)?",
    re.I,
)
_CLAUSE = re.compile(r"[,;:]|\.\s| but | while | whereas | and ")


@dataclass(frozen=True)
class Quantity:
    raw_value: float  # the number as written
    value: float  # in the dimension's base unit when the unit is known
    dim: str | None  # None = bare count / noun, e.g. "30 classrooms" or "5000 adults"
    raw: str
    context: frozenset  # content words of the clause around the number (the thing measured)
    noun: str = ""
    pp: bool = False  # "percentage points" is not a percent
    wide: frozenset = frozenset()  # every nearby content word (evidence side)
    after: frozenset = frozenset()  # stems of the next few words: what is being counted


_BREAK = frozenset(
    "across in at from with to for by who whom which were was are is among within over under "
    "between during after before per than".split()
)


def _phrase(toks: list[str]) -> list[str]:
    """The counted noun phrase: up to three words after the number, ending at a preposition."""
    out = []
    for t in toks[:3]:
        if t in STOP or t in _BREAK:
            break
        out.append(t)
    return out


def extract(text: str) -> list[Quantity]:
    out = []
    low = text
    for m in _NUM.finditer(low):
        word = m.group(1).lower().replace(",", "")
        unit = (m.group(2) or "").strip().lower()
        try:
            val = float(WORD_NUM[word]) if word in WORD_NUM else float(word)
        except ValueError:
            continue
        if word in WORD_NUM and not (unit in UNITS or unit.startswith("per")):
            continue  # "two" alone is a word, not a measured quantity
        pp, dim, factor, noun = False, None, 1.0, ""
        rest = low[m.end() :].lower().lstrip()
        if unit == "percentage":
            unit, pp = "percent", rest.startswith("point")
        elif unit.startswith("per") and "cent" in unit:
            unit = "percent"
        if unit in UNITS:
            dim, factor = UNITS[unit]
        elif unit and unit not in STOP:
            noun = unit
        # clause around the number: the outcome the number is attached to
        start, end = m.start(), m.end()
        left = _CLAUSE.split(low[:start])[-1]
        right = _CLAUSE.split(low[end:])[0]
        # what the number measures: the words just before it (minus change verbs); if there are
        # none, the words after it. Evidence side keeps both so a paraphrase can still match.
        near = content(left[-60:]) - _CHANGE - {noun}
        far = content(right[:60]) - _CHANGE - {noun}
        ctx = frozenset(near or far)
        nxt = frozenset(stem(t) for t in _phrase(tokens(low[end:])))
        if noun:
            nxt |= {stem(noun)}
        out.append(
            Quantity(val, val * factor, dim, m.group(0).strip(), ctx, noun, pp, near | far, nxt)
        )
    return out


def _same(a: Quantity, b: Quantity) -> bool:
    if a.dim != b.dim or a.pp != b.pp:
        return False
    return abs(a.value - b.value) <= 1e-9 * max(1.0, abs(a.value))


def check(claim: str, evidence: str) -> list[str]:
    """Reasons the claim's quantities are NOT supported by the evidence (empty = fine)."""
    cq, eq = extract(claim), extract(evidence)
    reasons: list[str] = []
    for q in cq:
        same_value = [e for e in eq if e.raw_value == q.raw_value or e.value == q.value]
        match = [e for e in eq if _same(q, e)]
        if match and q.dim is None and q.noun:
            # a bare count is bound to what it counts: "200 clinics" is not "200 patients"
            bound = [e for e in match if stem(q.noun) in e.after]
            if not bound:
                reasons.append("entity_mismatch")
                continue
            match = bound
        if not match:
            reasons.append("unit_mismatch" if same_value else "number_mismatch")
            continue
        if q.context:  # same value and unit: is it attached to the same outcome?
            if not any(not e.wide or (q.context & e.wide) for e in match):
                reasons.append("outcome_mismatch")
    return sorted(set(reasons))
