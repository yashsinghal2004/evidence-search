"""Named serving variants (A, B, D1, E, F, G) over shared models, plus the legacy mode names.

A variant is `(name, searcher mode, searcher)`; several variants share one BM25 index, encoder or
cross-encoder object, so memory stays bounded. The registry is an allowlist: requests can only
name variants that were configured at start-up, never filesystem paths."""

from __future__ import annotations

from dataclasses import dataclass, field


class StaleArtifactError(RuntimeError):
    """A model, tokenizer, index or corpus does not match what the configuration expects."""


@dataclass
class Variant:
    name: str
    mode: str  # Searcher mode: bm25 | dense | hybrid | rerank
    searcher: object
    label: str = ""
    description: str = ""
    fallback: tuple[str, ...] = ()  # used only when this variant is chosen through `auto`
    fingerprint: dict = field(default_factory=dict)

    @property
    def available(self) -> bool:
        return self.mode in self.searcher.available_modes

    @property
    def short_fingerprint(self) -> str:
        if not self.fingerprint:
            return "none"
        return "+".join(f"{k}:{str(v)[:12]}" for k, v in sorted(self.fingerprint.items()))

    def public(self) -> dict:
        return {
            "name": self.name,
            "mode": self.mode,
            "label": self.label or self.name,
            "description": self.description,
            "available": self.available,
            "fallback": list(self.fallback),
            "fingerprint": self.fingerprint,
        }


class VariantRegistry:
    def __init__(
        self,
        variants: dict[str, Variant],
        aliases: dict[str, str] | None = None,
        profile: str = "real",
        data_version: str = "",
        model_version: str = "",
    ):
        if not variants:
            raise ValueError("at least one variant is required")
        self.variants = variants
        self.aliases = aliases or {}
        self.profile = profile  # "fixture" (14 invented docs) or "real"
        self.data_version, self.model_version = data_version, model_version
        for a, target in self.aliases.items():
            if target not in variants:
                raise ValueError(f"alias {a!r} points at unknown variant {target!r}")

    @property
    def is_fixture(self) -> bool:
        return self.profile == "fixture"

    def names(self) -> list[str]:
        return list(self.variants)

    def resolve(self, name: str) -> Variant | None:
        """Variant for an exact name or a legacy mode alias; None when not configured."""
        name = self.aliases.get(name, name)
        return self.variants.get(name)

    def get(self, name: str) -> Variant:
        v = self.resolve(name)
        if v is None:
            raise KeyError(f"variant {name!r} is not configured (have {self.names()})")
        return v

    def all_searchers(self) -> list:
        seen, out = set(), []
        for v in self.variants.values():
            if id(v.searcher) not in seen:
                seen.add(id(v.searcher))
                out.append(v.searcher)
        return out

    def available_modes(self) -> set[str]:
        return {v.mode for v in self.variants.values() if v.available}

    def describe(self) -> list[dict]:
        return [v.public() for v in self.variants.values()]
