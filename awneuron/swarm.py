"""Core parallel NeuronSwarm dispatcher with per-neuron timeout budgets."""

from __future__ import annotations

import asyncio
import logging
import math
import time
from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger("awneuron.swarm")


@dataclass
class NeuronResult:
    """Output emitted by a single cognitive neuron firing."""

    neuron: str
    brick: str
    content: str = ""
    relevance: float = 0.0
    surprise: float = 0.0
    latency_ms: float = 0.0
    ok: bool = True
    source: str = ""
    error: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def score(self) -> float:
        """Combined ranking score prioritizing relevance plus world-model surprise."""
        rel = float(self.relevance)
        sur = float(self.surprise)
        if not math.isfinite(rel):
            rel = 0.0
        if not math.isfinite(sur):
            sur = 0.0
        return rel + 0.35 * max(0.0, sur)

    def to_dict(self) -> dict[str, Any]:
        return {
            "neuron": self.neuron,
            "brick": self.brick,
            "content": self.content,
            "relevance": round(float(self.relevance), 4),
            "surprise": round(float(self.surprise), 4),
            "latency_ms": round(float(self.latency_ms), 2),
            "ok": bool(self.ok),
            "source": self.source,
            "error": self.error,
            "metadata": self.metadata,
        }


@dataclass
class SwarmReport:
    """Aggregated parallel firing report from a NeuronSwarm."""

    query: str
    results: list[NeuronResult] = field(default_factory=list)
    total_latency_ms: float = 0.0
    selected: list[str] = field(default_factory=list)

    def active_results(self, min_relevance: float = 0.05) -> list[NeuronResult]:
        """Return non-empty results above ``min_relevance``, sorted by score descending."""
        kept = [
            r
            for r in self.results
            if r.ok
            and r.content.strip()
            and math.isfinite(float(r.relevance))
            and r.relevance >= min_relevance
        ]
        kept.sort(key=lambda r: r.score(), reverse=True)
        return kept

    def to_prompt_block(self, max_chars: int = 3200) -> str:
        """Render ranked neuron outputs into a compact prompt context block."""
        sections: list[str] = []
        used = 0
        for res in self.active_results():
            tag = res.neuron.upper()
            header = f"[{tag} ({res.brick})]"
            body = res.content.strip()
            block = f"{header}\n{body}"
            if used + len(block) > max_chars:
                rem = max_chars - used - len(header) - 8
                if rem <= 40:
                    break
                block = f"{header}\n{body[:rem].rstrip()}..."
            sections.append(block)
            used += len(block) + 2
        return "\n\n".join(sections)

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "selected": list(self.selected),
            "total_latency_ms": round(float(self.total_latency_ms), 2),
            "fired_count": len(self.results),
            "active_count": len(self.active_results()),
            "results": [r.to_dict() for r in self.results],
        }


class BaseNeuron(ABC):
    """Abstract base for all swarm neurons."""

    name: str = "base"
    brick: str = "core"
    description: str = ""
    budget_s: float = 3.0
    keywords: tuple[str, ...] = ()
    always_fire: bool = False

    def matches(self, query: str) -> bool:
        """Return True when this neuron should fire for ``query``."""
        if self.always_fire or not self.keywords:
            return True
        low = query.lower()
        return any(kw in low for kw in self.keywords)

    @abstractmethod
    async def fire(self, query: str, **kwargs: Any) -> NeuronResult:
        """Execute this neuron asynchronously and return a NeuronResult."""


class NeuronSwarm:
    """Parallel cognitive neuron swarm with per-neuron isolation and timeout budgets."""

    def __init__(self, neurons: Iterable[BaseNeuron] | None = None) -> None:
        self._neurons: dict[str, BaseNeuron] = {}
        if neurons is not None:
            for n in neurons:
                self.register(n)

    def register(self, neuron: BaseNeuron) -> None:
        self._neurons[neuron.name] = neuron

    def unregister(self, name: str) -> None:
        self._neurons.pop(name, None)

    def list_neurons(self) -> list[dict[str, Any]]:
        return [
            {
                "name": n.name,
                "brick": n.brick,
                "description": n.description,
                "budget_s": n.budget_s,
                "always_fire": n.always_fire,
                "keywords": list(n.keywords),
            }
            for n in self._neurons.values()
        ]

    def select_neurons(
        self,
        query: str,
        only: Sequence[str] | None = None,
        fire_all: bool = False,
    ) -> list[BaseNeuron]:
        if only:
            wanted = {name.strip().lower() for name in only if name and name.strip()}
            return [
                n
                for n in self._neurons.values()
                if n.name.lower() in wanted or n.brick.lower() in wanted
            ]
        if fire_all:
            return list(self._neurons.values())
        matched = [n for n in self._neurons.values() if n.matches(query)]
        return matched if matched else list(self._neurons.values())

    async def _fire_one(
        self,
        neuron: BaseNeuron,
        query: str,
        kwargs: dict[str, Any],
    ) -> NeuronResult:
        t0 = time.perf_counter()
        try:
            res = await asyncio.wait_for(neuron.fire(query, **kwargs), timeout=neuron.budget_s)
            if res.latency_ms <= 0.0:
                res.latency_ms = (time.perf_counter() - t0) * 1000.0
            return res
        except asyncio.TimeoutError:
            dt = (time.perf_counter() - t0) * 1000.0
            logger.debug("Neuron %s timed out after %.1fms", neuron.name, dt)
            return NeuronResult(
                neuron=neuron.name,
                brick=neuron.brick,
                ok=False,
                error=f"timeout ({neuron.budget_s}s)",
                latency_ms=dt,
            )
        except Exception as exc:  # noqa: BLE001 - isolate single neuron failures
            dt = (time.perf_counter() - t0) * 1000.0
            logger.debug("Neuron %s failed: %s", neuron.name, exc)
            return NeuronResult(
                neuron=neuron.name,
                brick=neuron.brick,
                ok=False,
                error=f"{type(exc).__name__}: {exc}",
                latency_ms=dt,
            )

    async def fire(
        self,
        query: str,
        *,
        only: Sequence[str] | None = None,
        fire_all: bool = False,
        **kwargs: Any,
    ) -> SwarmReport:
        """Fire selected neurons concurrently and return a ranked SwarmReport."""
        t0 = time.perf_counter()
        chosen = self.select_neurons(query, only=only, fire_all=fire_all)
        results = await asyncio.gather(*(self._fire_one(n, query, kwargs) for n in chosen))
        return SwarmReport(
            query=query,
            results=list(results),
            total_latency_ms=(time.perf_counter() - t0) * 1000.0,
            selected=[n.name for n in chosen],
        )

    def fire_sync(
        self,
        query: str,
        *,
        only: Sequence[str] | None = None,
        fire_all: bool = False,
        **kwargs: Any,
    ) -> SwarmReport:
        """Synchronous convenience wrapper around ``fire()``."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.fire(query, only=only, fire_all=fire_all, **kwargs))
        # Already inside a running event loop: execute in a dedicated worker thread.
        import concurrent.futures

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
            return ex.submit(
                lambda: asyncio.run(self.fire(query, only=only, fire_all=fire_all, **kwargs))
            ).result()
