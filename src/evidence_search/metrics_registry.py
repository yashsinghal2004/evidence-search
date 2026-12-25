"""Tiny Prometheus-text metrics registry with bounded labels (no queries/doc text/user ids)."""

from __future__ import annotations

import threading
from collections import defaultdict

BUCKETS = (5, 10, 25, 50, 100, 250, 500, 1000, 2500, 5000)  # milliseconds


class Metrics:
    def __init__(self):
        self.lock = threading.Lock()
        self.counters: dict[tuple, float] = defaultdict(float)
        self.hist: dict[tuple, list[float]] = {}
        self.gauges: dict[str, float] = {}

    def inc(self, name: str, **labels) -> None:
        with self.lock:
            self.counters[(name, tuple(sorted(labels.items())))] += 1

    def observe(self, name: str, ms: float, **labels) -> None:
        key = (name, tuple(sorted(labels.items())))
        with self.lock:
            h = self.hist.setdefault(key, [0.0] * (len(BUCKETS) + 2))  # buckets..., sum, count
            for i, b in enumerate(BUCKETS):
                if ms <= b:
                    h[i] += 1
            h[-2] += ms
            h[-1] += 1

    def set(self, name: str, value: float) -> None:
        with self.lock:
            self.gauges[name] = value

    @staticmethod
    def _lbl(labels: tuple, extra: str = "") -> str:
        parts = [f'{k}="{v}"' for k, v in labels] + ([extra] if extra else [])
        return "{" + ",".join(parts) + "}" if parts else ""

    def render(self) -> str:
        """Prometheus text exposition (with # TYPE lines so strict parsers classify each family)."""
        lines: list[str] = []
        typed: set[str] = set()

        def declare(name: str, kind: str) -> None:
            if name not in typed:
                typed.add(name)
                lines.append(f"# TYPE {name} {kind}")

        with self.lock:
            for (name, labels), v in sorted(self.counters.items()):
                declare(name, "counter")
                lines.append(f"{name}{self._lbl(labels)} {v:g}")
            for (name, labels), h in sorted(self.hist.items()):
                declare(name, "histogram")
                for i, b in enumerate(BUCKETS):
                    le = f'le="{b}"'
                    lines.append(f"{name}_bucket{self._lbl(labels, le)} {h[i]:g}")
                inf = 'le="+Inf"'
                lines.append(f"{name}_bucket{self._lbl(labels, inf)} {h[-1]:g}")
                lines.append(f"{name}_sum{self._lbl(labels)} {h[-2]:g}")
                lines.append(f"{name}_count{self._lbl(labels)} {h[-1]:g}")
            for name, v in sorted(self.gauges.items()):
                declare(name.split("{")[0], "gauge")
                lines.append(f"{name} {v:g}")
        return "\n".join(lines) + "\n"
