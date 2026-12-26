"""Small, dependency-free text helpers shared by the extractive baseline and the verifier."""

from __future__ import annotations

import re

STOP = frozenset(
    "a an and are as at be been being by can could did do does for from had has have how in is it "
    "its of on or that the their there these this those to was were what when which who whom why "
    "will with would than then they them his her he she we you i not no".split()
)
NEG_CUES = frozenset(
    "no not never without neither nor none cannot failed fail fails lack lacked absence absent "
    "unable unchanged nonsignificant insignificant".split()
)
# direction words: a claim and its evidence must lean the same way
UP = frozenset(
    "increase increased increases increasing higher elevated raise raised improve improved "
    "improves greater more rise rose gain gained strengthens strengthened".split()
)
DOWN = frozenset(
    "decrease decreased decreases decreasing lower lowered reduce reduced reduces fewer less "
    "decline declined fall fell worsen worsened shorten shortened weaker weakened".split()
)
POPULATION = frozenset(
    "mice mouse rats rat humans human patients children infants adults women men elderly "
    "zebrafish cells monkeys primates pigs rabbits animals".split()
)
UNIVERSAL = frozenset("all every everyone always everybody universally".split())
_TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")
URLISH = re.compile(r"(?i)\b(?:https?://|www\.|ftp://|data:|javascript:)\S*")


def stem(w: str) -> str:
    """Tiny suffix stripper, consistent across inflections (increase/increased/increases)."""
    if len(w) > 4 and w.endswith("ies"):
        w = w[:-3] + "y"
    elif len(w) > 4 and w.endswith(("sses", "xes", "ches", "shes")):
        w = w[:-2]
    elif len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
        w = w[:-1]
    for suf in ("ing", "ed"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            w = w[: -len(suf)]
            break
    if len(w) > 4 and w.endswith("e"):
        w = w[:-1]
    return w


def tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower().replace("n't", " not"))


def content(text: str) -> set[str]:
    return {stem(t) for t in tokens(text) if t not in STOP and t not in NEG_CUES and len(t) > 1}


def numbers(text: str) -> set[str]:
    return {n.rstrip("0").rstrip(".") if "." in n else n for n in _NUMBER.findall(text)}


def sentences(text: str) -> list[tuple[int, int]]:
    """Character spans (start, end) of sentences in `text`, no leading/trailing whitespace."""
    spans, pos = [], 0
    for m in _SENT.finditer(text):
        spans.append((pos, m.start()))
        pos = m.end()
    spans.append((pos, len(text)))
    return [(a, b) for a, b in spans if text[a:b].strip()]


def negated(text: str) -> bool:
    return any(t in NEG_CUES for t in tokens(text))


def direction(text: str) -> int:
    toks = set(tokens(text))
    up, down = bool(toks & UP), bool(toks & DOWN)
    if up and not down:
        return 1
    return -1 if down and not up else 0
