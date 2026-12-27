"""Query-side techniques: follow-up condensation, optional LLM rewriting, multi-query fusion.

All of it is OFF unless a request carries `history` (condensation) or `EVIDENCE_MULTI_QUERY` > 0
(multi-query), and none of it can widen what an answer may cite: rewritten queries only change which
documents are RETRIEVED. The passages are still exact spans of stored text and every claim still
passes the citation and support checks against the user's own question.

  * condense()   : a follow-up such as "what about older adults?" becomes a standalone query using
                   the previous questions. Deterministic rules by default; an LLM rewriter may
                   improve on them, and any rewriter failure falls back to the rules.
  * variants()   : up to n paraphrases of the question for multi-query retrieval; the rankings are
                   merged with reciprocal rank fusion (fusion.rrf), the same fusion the hybrid
                   retriever uses.
  * Rewriter output is untrusted: one line, bounded length, no URLs, must still be about the
    original question (shares a content term). Anything else is discarded.

HyDE (retrieve with a model-written hypothetical abstract) is deliberately not implemented: with a
small local model it invents terms, and no measurement here supports it."""

from __future__ import annotations

import json
import urllib.error
import urllib.request

from ..fusion import rrf
from .policy import URLISH
from .textnorm import content, tokens

MAX_HISTORY_TURNS = 4
MAX_QUERY_CHARS = 300
FOLLOWUP_CUES = frozenset(
    "it its they them their this that these those there he she his her also another same "
    "otherwise instead".split()
)
_WHAT_ABOUT = ("what about", "how about", "and for", "and in", "and what", "what if")

REWRITE_PROMPT = (
    "Rewrite the user's last question as ONE standalone search query for a scientific abstract "
    "search engine, using the earlier questions only to resolve references such as 'it' or 'they'. "
    "Output the query on a single line and nothing else."
)
VARIANT_PROMPT = (
    "Write {n} different search queries, one per line, that a scientist might use to find "
    "abstracts answering the question. Use synonyms and alternative terminology. Output only the "
    "queries."
)


def is_followup(question: str) -> bool:
    q = question.lower().strip()
    toks = tokens(q)
    if not toks:
        return False
    return (
        q.startswith(_WHAT_ABOUT)
        or len(content(question)) <= 2
        or bool(FOLLOWUP_CUES & set(toks[:6]))
    )


def condense_rule(question: str, history: list[str]) -> str:
    """Deterministic standalone query: previous question's terms plus the follow-up."""
    history = [h.strip() for h in history if h and h.strip()][-MAX_HISTORY_TURNS:]
    if not history or not is_followup(question):
        return question
    return (history[-1].rstrip("?. ") + " " + question.strip())[:MAX_QUERY_CHARS]


def valid_rewrite(candidate: str, question: str, history: list[str] | None = None) -> str | None:
    """A rewriter's line, or None if it is not acceptable as a search query."""
    line = (candidate or "").strip().strip("\"'`").splitlines()[0].strip() if candidate else ""
    if not line or len(line) > MAX_QUERY_CHARS or URLISH.search(line):
        return None
    anchor = content(question) | {t for h in (history or []) for t in content(h)}
    return line if anchor & content(line) else None


def condense(question: str, history: list[str], rewriter=None) -> tuple[str, str]:
    """Returns (standalone_query, method) where method is none | rules | llm."""
    history = [h.strip() for h in history if h and h.strip()][-MAX_HISTORY_TURNS:]
    if not history or not is_followup(question):
        return question, "none"
    if rewriter is not None:
        try:
            raw = rewriter.complete(REWRITE_PROMPT, _turns(question, history))
            got = valid_rewrite(raw, question, history)
        except Exception:  # noqa: BLE001 - a rewriter outage must never fail the request
            got = None
        if got:
            return got, "llm"
    return condense_rule(question, history), "rules"


def _turns(question: str, history: list[str]) -> str:
    return json.dumps({"earlier_questions": history, "last_question": question}, ensure_ascii=True)


def variants(question: str, rewriter, n: int) -> list[str]:
    """Up to n distinct validated paraphrases (never the question itself). [] without a rewriter."""
    if rewriter is None or n <= 0:
        return []
    try:
        raw = rewriter.complete(VARIANT_PROMPT.format(n=n), question)
    except Exception:  # noqa: BLE001
        return []
    seen, out = {question.strip().lower()}, []
    for line in (raw or "").splitlines():
        v = valid_rewrite(line.lstrip("-*0123456789. )"), question)
        if v and v.lower() not in seen:
            seen.add(v.lower())
            out.append(v)
        if len(out) >= n:
            break
    return out


def fuse_rankings(rankings: list[list[str]], top_k: int) -> list[str]:
    """Reciprocal rank fusion of several document rankings (the first listed breaks ties)."""
    if len(rankings) == 1:
        return rankings[0][:top_k]
    return [d for d, _ in rrf({str(i): r for i, r in enumerate(rankings)}, top_k=top_k)]


class ProviderRewriter:
    """Plain chat completion against the SAME OpenAI-compatible endpoint as the generator, with the
    same safety properties: loopback unless external use is enabled, token ceiling reserved before
    the call and settled after, small output cap, short timeout, key from the environment only."""

    def __init__(self, provider, *, max_tokens: int = 96, timeout_s: float = 5.0):
        self.p, self.max_tokens, self.timeout_s = provider, max_tokens, timeout_s

    @classmethod
    def from_provider(cls, provider):
        return None if provider is None or not hasattr(provider, "url") else cls(provider)

    def complete(self, system: str, user: str) -> str:
        p = self.p
        body = json.dumps(
            {
                "model": p.model,
                "temperature": 0,
                "max_tokens": self.max_tokens,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            }
        ).encode()
        headers = {"Content-Type": "application/json"}
        if getattr(p, "_key", None):
            headers["Authorization"] = "Bearer " + p._key
        reserve = len(body) // 3 + 1 + self.max_tokens
        ceiling = getattr(p, "ceiling", None)
        if ceiling is not None and not ceiling.reserve(reserve):
            raise RuntimeError("token_ceiling")
        usage, dispatched = None, True
        try:
            req = urllib.request.Request(p.url, body, headers, method="POST")
            with urllib.request.urlopen(req, timeout=self.timeout_s) as r:  # noqa: S310
                payload = json.loads(r.read(200_000))
            u = payload.get("usage") or {}
            usage = {
                "input_tokens": u.get("prompt_tokens"),
                "output_tokens": u.get("completion_tokens"),
            }
            return payload["choices"][0]["message"]["content"]
        except urllib.error.URLError as exc:
            dispatched = not isinstance(getattr(exc, "reason", None), ConnectionRefusedError)
            raise
        finally:
            if ceiling is not None:
                if dispatched:  # unknown usage keeps the whole reservation charged
                    ceiling.settle(reserve, usage)
                else:  # never reached the provider: give the reservation back
                    ceiling.release(reserve)
